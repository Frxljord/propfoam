// foam_io.cpp: minimal OpenFOAM file reader/writer. See foam_io.hpp.
#include "foam_io.hpp"
#include <functional>

#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace gf {

static std::string slurp(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss; ss << f.rdbuf(); return ss.str();
}

static int elemSize(const std::string& t)
{
    if (t == "label") return 4;
    if (t == "scalar") return 8;
    if (t == "vector") return 24;
    if (t == "symmTensor") return 48;
    if (t == "tensor") return 72;
    if (t == "sphericalTensor") return 8;
    throw std::runtime_error("unknown List type " + t);
}

// ---------------------------------------------------------------- tokenizer
struct Lexer {
    const std::string& d; size_t p; bool binary;
    std::string dir;                  // of the file being read: #include paths are relative to it
    std::vector<const Dict*> scope;   // enclosing dictionaries, for $variables
    Lexer(const std::string& data, size_t pos, bool bin) : d(data), p(pos), binary(bin) {}
    void skip()
    {
        for (;;) {
            while (p < d.size() && std::isspace((unsigned char)d[p])) ++p;
            if (p + 1 < d.size() && d[p] == '/' && d[p + 1] == '/') { while (p < d.size() && d[p] != '\n') ++p; continue; }
            if (p + 1 < d.size() && d[p] == '/' && d[p + 1] == '*') { size_t e = d.find("*/", p + 2); p = (e == std::string::npos) ? d.size() : e + 2; continue; }
            break;
        }
    }
    bool eof() { skip(); return p >= d.size(); }
    Token next()
    {
        skip();
        if (p >= d.size()) throw std::runtime_error("unexpected EOF");
        Token t; char c = d[p];
        if (c == '"') {
            size_t e = d.find('"', p + 1); t.kind = Token::STRING; t.s = d.substr(p + 1, e - p - 1); p = e + 1; return t;
        }
        if (std::strchr("(){}[];", c)) { t.kind = Token::PUNCT; t.s = std::string(1, c); ++p; return t; }
        size_t s = p;
        // word or number: stop at whitespace or punctuation (but allow '(' inside List<...> / regex keys handled by caller)
        if (c == '#' || c == '$' || std::isalpha((unsigned char)c) || c == '_') {
            // words may contain <> . : and, for "(a|b)" keys, are handled at the dict level
            // OpenFOAM word semantics: balanced (...) directly attached to a word belong to it, e.g. grad(U), div((nuEff*dev2(T(grad(U)))))
            int depth = 0;
            while (p < d.size()) {
                const char q = d[p];
                if (q == '(') { ++depth; ++p; continue; }
                if (q == ')') { if (depth == 0) break; --depth; ++p; continue; }
                if (depth == 0 && (std::isspace((unsigned char)q) || std::strchr("{}[];\"", q))) break;
                ++p;
            }
            t.kind = Token::WORD; t.s = d.substr(s, p - s); return t;
        }
        while (p < d.size() && !std::isspace((unsigned char)d[p]) && !std::strchr("(){}[];\"", d[p])) ++p;
        t.s = d.substr(s, p - s);
        char* end = nullptr; t.num = std::strtod(t.s.c_str(), &end);
        t.kind = (end && *end == '\0') ? Token::NUMBER : Token::WORD;
        return t;
    }
    Token peek() { size_t q = p; Token t = next(); p = q; return t; }
    // read a binary blob after "N(" : count elements of type
    std::string blob(long n, int es)
    {
        // p points just after '('
        std::string b = d.substr(p, size_t(n) * es); p += size_t(n) * es;
        skip(); if (p >= d.size() || d[p] != ')') throw std::runtime_error("binary blob not closed");
        ++p; return b;
    }
};

static std::shared_ptr<Dict> parseDict(Lexer& L, bool topLevel);

// parse the value tokens of an entry up to ';' (handles List<T> N(blob) in binary, nested parentheses)
static void parseEntryTokens(Lexer& L, std::vector<Token>& out)
{
    int depth = 0;
    for (;;) {
        Token t = L.next();
        if (t.kind == Token::PUNCT && t.s[0] == ';' && depth == 0) return;
        if (t.kind == Token::WORD && t.s.rfind("List<", 0) == 0) {
            std::string type = t.s.substr(5, t.s.size() - 6);
            Token n = L.next();
            if (n.kind != Token::NUMBER) throw std::runtime_error("List size expected");
            Token op = L.next();
            if (op.isPunct('{')) { // uniform list N{value}
                Token v; std::vector<Token> inner; int dd = 0;
                for (;;) { Token q = L.next(); if (q.isPunct('}') && dd == 0) break; if (q.isPunct('(')) ++dd; if (q.isPunct(')')) --dd; inner.push_back(q); }
                Token b; b.kind = Token::BLOB; b.s = type + "{}"; b.count = long(n.num);
                out.push_back(t); out.push_back(n);
                for (auto& q : inner) out.push_back(q);
                out.back(); // keep as tokens; caller handles
                continue;
            }
            if (!op.isPunct('(')) throw std::runtime_error("List ( expected");
            Token b; b.kind = Token::BLOB; b.s = type; b.count = long(n.num);
            if (L.binary) b.bytes = L.blob(b.count, elemSize(type));
            else {
                // ascii: collect numbers until matching ')'
                std::vector<double> v; int dd = 1;
                while (dd > 0) {
                    Token q = L.next();
                    if (q.isPunct('(')) ++dd; else if (q.isPunct(')')) --dd; else if (q.kind == Token::NUMBER) v.push_back(q.num);
                }
                if (type == "label") { std::vector<int32_t> iv(v.begin(), v.end()); b.bytes.assign((char*)iv.data(), iv.size() * 4); }
                else b.bytes.assign((char*)v.data(), v.size() * 8);
            }
            out.push_back(b);
            continue;
        }
        if (t.isPunct('{') && depth == 0) { // sub dict inside a primitive entry: not expected
            throw std::runtime_error("unexpected { in entry");
        }
        if (t.isPunct('(')) ++depth;
        if (t.isPunct(')')) --depth;
        out.push_back(t);
    }
}

static std::shared_ptr<Dict> parseDict(Lexer& L, bool topLevel);

// #include "file": the file's entries become part of D
static void include(Lexer& L, Dict& D, bool required)
{
    const Token name = L.next();
    std::filesystem::path path(name.s);
    if (path.is_relative()) path = std::filesystem::path(L.dir) / path;
    if (!std::filesystem::exists(path)) { if (required) throw std::runtime_error("#include: cannot open " + path.string()); return; }
    const std::string data = slurp(path.string());
    Lexer in(data, 0, false); in.dir = path.parent_path().string();
    if (!in.eof() && in.peek().s == "FoamFile") { in.next(); in.next(); parseDict(in, false); }
    in.scope = L.scope; in.scope.push_back(&D);
    const std::shared_ptr<Dict> inc = parseDict(in, true);
    for (auto& e : inc->entries) D.entries.push_back(std::move(e));
}

// replace $name by the tokens of that entry, taken from D or an enclosing dictionary
static void expand(const Lexer& L, const Dict& D, std::vector<Token>& tokens)
{
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i].kind != Token::WORD || tokens[i].s.size() < 2 || tokens[i].s[0] != '$') continue;
        const std::string name = tokens[i].s.substr(1);
        const Entry* e = D.find(name);
        for (auto it = L.scope.rbegin(); !e && it != L.scope.rend(); ++it) e = (*it)->find(name);
        if (!e || e->isDict()) throw std::runtime_error("undefined variable $" + name);
        const std::vector<Token> value = e->tokens;
        tokens.erase(tokens.begin() + i);
        tokens.insert(tokens.begin() + i, value.begin(), value.end());
        i += value.size() - 1;
    }
}

static std::shared_ptr<Dict> parseDict(Lexer& L, bool topLevel)
{
    auto D = std::make_shared<Dict>();
    for (;;) {
        if (topLevel && L.eof()) return D;
        Token k = L.next();
        if (k.isPunct('}')) { if (topLevel) throw std::runtime_error("unbalanced }"); return D; }
        std::string key;
        if (k.kind == Token::STRING) key = k.s;
        else if (k.isPunct('(')) { // regex key like "(U|k|omega)" written without quotes
            int dd = 1; key = "(";
            while (dd > 0) { char c = L.d[L.p++]; if (c == '(') ++dd; if (c == ')') --dd; key += c; }
        }
        else key = k.s;
        Token n = L.peek();
        Entry e;
        if (n.isPunct('{')) { L.next(); L.scope.push_back(D.get()); e.dict = parseDict(L, false); L.scope.pop_back(); }
        else if (key == "#include" || key == "#includeIfPresent") { include(L, *D, key == "#include"); continue; }
        else if (key.size() && key[0] == '#') { // other directives: skip to end of line
            while (L.p < L.d.size() && L.d[L.p] != '\n') ++L.p; continue;
        }
        else { parseEntryTokens(L, e.tokens); expand(L, *D, e.tokens); }
        D->entries.emplace_back(key, std::move(e));
    }
}

std::string Entry::text() const
{
    std::string s;
    for (auto& t : tokens) { if (!s.empty()) s += ' '; s += t.s; }
    return s;
}

const Entry* Dict::find(const std::string& k) const
{
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) if (it->first == k) return &it->second;
    for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
        const std::string& key = it->first;
        if (key.find_first_of("(|*.") != std::string::npos) {
            try { if (std::regex_match(k, std::regex(key))) return &it->second; } catch (...) {}
        }
    }
    return nullptr;
}
const Entry& Dict::at(const std::string& k) const
{
    const Entry* e = find(k); if (!e) throw std::runtime_error("missing entry " + k); return *e;
}
const Dict& Dict::sub(const std::string& k) const
{
    const Entry& e = at(k); if (!e.isDict()) throw std::runtime_error(k + " is not a dictionary"); return *e.dict;
}
double Dict::scalar(const std::string& k) const
{
    const Entry& e = at(k);
    for (auto it = e.tokens.rbegin(); it != e.tokens.rend(); ++it) if (it->kind == Token::NUMBER) return it->num;
    throw std::runtime_error("no number in " + k);
}
double Dict::scalarOr(const std::string& k, double d) const { return find(k) ? scalar(k) : d; }
std::string Dict::word(const std::string& k) const
{
    const Entry& e = at(k);
    if (e.tokens.empty()) throw std::runtime_error("empty " + k);
    return e.tokens[0].s;
}
std::string Dict::wordOr(const std::string& k, const std::string& d) const { return find(k) ? word(k) : d; }
std::array<double, 3> Dict::vec(const std::string& k) const
{
    const Entry& e = at(k); std::array<double, 3> v{}; int i = 0;
    for (auto& t : e.tokens) if (t.kind == Token::NUMBER && i < 3) v[i++] = t.num;
    if (i != 3) throw std::runtime_error("vector expected for " + k);
    return v;
}

FoamFile readFoamFile(const std::string& path)
{
    FoamFile F; F.data = slurp(path);
    size_t h = F.data.find("FoamFile");
    if (h == std::string::npos) throw std::runtime_error("no FoamFile header in " + path);
    Lexer L(F.data, h + 8, false);
    Token o = L.next(); if (!o.isPunct('{')) throw std::runtime_error("bad header");
    F.header = *parseDict(L, false);
    F.binary = F.header.wordOr("format", "ascii") == "binary";
    if (F.header.find("arch")) {
        std::string a = F.header.at("arch").tokens[0].s;
        if (a.find("label=32") == std::string::npos || a.find("scalar=64") == std::string::npos)
            throw std::runtime_error("unsupported arch " + a + " in " + path);
    }
    F.bodyStart = L.p;
    return F;
}

Dict parseDictFile(const std::string& path)
{
    FoamFile F = readFoamFile(path);
    Lexer L(F.data, F.bodyStart, F.binary);
    L.dir = std::filesystem::path(path).parent_path().string();
    return *parseDict(L, true);
}

Dict parsePlainDictFile(const std::string& path)
{
    const std::string data = slurp(path);
    Lexer L(data, 0, false);
    L.dir = std::filesystem::path(path).parent_path().string();
    return *parseDict(L, true);
}

// top-level list "N ( ... )"
template<class T>
static std::vector<T> readTopList(const FoamFile& F, size_t& pos, int nComp)
{
    Lexer L(F.data, pos, F.binary);
    Token n = L.next(); if (n.kind != Token::NUMBER) throw std::runtime_error("list size expected");
    long N = long(n.num);
    Token op = L.next(); if (!op.isPunct('(')) throw std::runtime_error("( expected");
    std::vector<T> v(size_t(N) * nComp);
    if (F.binary) {
        std::string b = L.blob(N, int(sizeof(T)) * nComp);
        std::memcpy(v.data(), b.data(), b.size());
    } else {
        size_t i = 0; int dd = 1;
        while (dd > 0) {
            Token q = L.next();
            if (q.isPunct('(')) ++dd; else if (q.isPunct(')')) --dd; else if (q.kind == Token::NUMBER) v.at(i++) = T(q.num);
        }
        if (i != v.size()) throw std::runtime_error("ascii list size mismatch");
    }
    pos = L.p;
    return v;
}

std::vector<int32_t> readLabelList(const std::string& path)
{
    FoamFile F = readFoamFile(path); size_t p = F.bodyStart; return readTopList<int32_t>(F, p, 1);
}
std::vector<double> readPointField(const std::string& path)
{
    FoamFile F = readFoamFile(path); size_t p = F.bodyStart; return readTopList<double>(F, p, 3);
}
void readFaceCompactList(const std::string& path, std::vector<int32_t>& offsets, std::vector<int32_t>& labels)
{
    FoamFile F = readFoamFile(path);
    std::string cls = F.header.word("class");
    size_t p = F.bodyStart;
    if (cls == "faceCompactList") {
        offsets = readTopList<int32_t>(F, p, 1);
        labels = readTopList<int32_t>(F, p, 1);
        return;
    }
    if (cls != "faceList") throw std::runtime_error("unsupported faces class " + cls);
    if (F.binary) throw std::runtime_error("binary faceList not supported");
    Lexer L(F.data, p, false);
    Token n = L.next(); long N = long(n.num); L.next();
    offsets.assign(1, 0); labels.clear();
    for (long f = 0; f < N; ++f) {
        Token k = L.next(); long m = long(k.num); L.next();
        for (long j = 0; j < m; ++j) labels.push_back(int32_t(L.next().num));
        L.next(); offsets.push_back(int32_t(labels.size()));
    }
}

std::vector<PatchInfo> readBoundary(const std::string& path)
{
    FoamFile F = readFoamFile(path);
    Lexer L(F.data, F.bodyStart, false);
    Token n = L.next(); long N = long(n.num); L.next();
    std::vector<PatchInfo> P;
    for (long i = 0; i < N; ++i) {
        PatchInfo pi; pi.name = L.next().s; L.next();
        Dict d = *parseDict(L, false);
        pi.type = d.word("type"); pi.nFaces = int(d.scalar("nFaces")); pi.startFace = int(d.scalar("startFace"));
        P.push_back(pi);
    }
    return P;
}

std::map<std::string, std::vector<int32_t>> readCellZones(const std::string& path)
{
    std::map<std::string, std::vector<int32_t>> Z;
    FoamFile F = readFoamFile(path);
    Lexer L(F.data, F.bodyStart, F.binary);
    Token n = L.next(); long N = long(n.num); L.next();
    for (long i = 0; i < N; ++i) {
        std::string name = L.next().s; L.next();
        Dict d = *parseDict(L, false);
        const Entry& e = d.at("cellLabels");
        for (auto& t : e.tokens) if (t.kind == Token::BLOB) {
            std::vector<int32_t> v(size_t(t.count)); std::memcpy(v.data(), t.bytes.data(), v.size() * 4); Z[name] = v;
        }
        if (!Z.count(name)) {   // ascii: List<label> N ( ... )
            std::vector<int32_t> v;
            for (auto& t : e.tokens) if (t.kind == Token::NUMBER) v.push_back(int32_t(t.num));
            if (!v.empty() && size_t(v.front()) == v.size() - 1) v.erase(v.begin());
            Z[name] = v;
        }
    }
    return Z;
}

std::vector<double> fieldEntry(const Entry& e, long n, int nComp)
{
    std::vector<double> v;
    if (e.tokens.empty()) throw std::runtime_error("empty field entry");
    const std::string& kind = e.tokens[0].s;
    if (kind == "uniform") {
        std::vector<double> u;
        for (size_t i = 1; i < e.tokens.size(); ++i) if (e.tokens[i].kind == Token::NUMBER) u.push_back(e.tokens[i].num);
        if (int(u.size()) != nComp) throw std::runtime_error("uniform value has wrong component count");
        v.resize(size_t(n) * nComp);
        for (long i = 0; i < n; ++i) for (int c = 0; c < nComp; ++c) v[size_t(i) * nComp + c] = u[c];
        return v;
    }
    if (kind == "nonuniform") {
        for (auto& t : e.tokens) if (t.kind == Token::BLOB) {
            if (t.count != n) throw std::runtime_error("nonuniform size mismatch");
            v.resize(size_t(n) * nComp);
            if (t.bytes.size() != v.size() * 8) throw std::runtime_error("nonuniform component mismatch");
            std::memcpy(v.data(), t.bytes.data(), t.bytes.size());
            return v;
        }
        // "nonuniform List<scalar> 0()" -> parsed as blob with count 0; handled above
        if (n == 0) return v;
    }
    throw std::runtime_error("unsupported field entry " + kind);
}

VolFieldData readVolField(const std::string& path, long nCells, const std::vector<PatchInfo>& patches, int nComp)
{
    Dict d = parseDictFile(path);
    VolFieldData f; f.nComp = nComp;
    f.internal = fieldEntry(d.at("internalField"), nCells, nComp);
    const Dict& bf = d.sub("boundaryField");
    for (auto& p : patches) {
        const Entry* e = bf.find(p.name);
        if (!e || !e->isDict()) throw std::runtime_error("no boundaryField entry for " + p.name + " in " + path);
        PatchFieldData pf; pf.dict = *e->dict; pf.type = pf.dict.word("type");
        if (pf.dict.find("value")) pf.value = fieldEntry(pf.dict.at("value"), p.nFaces, nComp);
        f.patches[p.name] = std::move(pf);
    }
    return f;
}

void writeVolField(const std::string& path, const std::string& name, const std::string& cls, const std::string& dims,
                   int nComp, const std::vector<double>& internal,
                   const std::vector<PatchInfo>& patches, const std::vector<std::vector<double>>& patchValues,
                   const std::map<std::string, PatchFieldData>* bc)
{
    std::ofstream o(path);
    o.precision(17);
    o << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       " << cls
      << ";\n    object      " << name << ";\n}\n\ndimensions      " << dims << ";\n\n";
    auto list = [&](const std::vector<double>& v) {
        long n = long(v.size()) / nComp;
        o << "nonuniform List<" << (nComp == 1 ? "scalar" : nComp == 3 ? "vector" : "tensor") << ">\n" << n << "\n(\n";
        for (long i = 0; i < n; ++i) {
            if (nComp == 1) o << v[size_t(i)] << '\n';
            else { o << '('; for (int c = 0; c < nComp; ++c) o << v[size_t(i) * nComp + c] << (c + 1 < nComp ? " " : ""); o << ")\n"; }
        }
        o << ")\n";
    };
    // dictionary entry printer (re-serialises parsed OpenFOAM tokens)
    std::function<void(const Dict&, int)> printDict;
    auto printEntry = [&](const std::string& key, const Entry& e, int ind) {
        const std::string pad(ind, ' ');
        if (e.isDict()) { o << pad << key << "\n" << pad << "{\n"; printDict(*e.dict, ind + 4); o << pad << "}\n"; return; }
        o << pad << key;
        for (const Token& t : e.tokens) {
            o << ' ';
            if (t.kind == Token::BLOB) {            // binary list read from the input: re-written as ascii
                const size_t nv = t.bytes.size() / sizeof(double), nc = t.count ? nv / size_t(t.count) : 1;
                if (t.bytes.size() % sizeof(double) || (t.count && nv % size_t(t.count))) throw std::runtime_error("writeVolField: cannot re-write binary entry " + key);
                if (&t == &e.tokens.front() || (&t)[-1].s.rfind("List<", 0) != 0)
                    o << "List<" << (nc == 3 ? "vector" : nc == 6 ? "symmTensor" : nc == 9 ? "tensor" : "scalar") << "> ";
                o << t.count << "\n(\n";
                for (size_t i = 0; i < size_t(t.count); ++i) {
                    if (nc > 1) o << '(';
                    for (size_t c = 0; c < nc; ++c) { double v; std::memcpy(&v, t.bytes.data() + (i * nc + c) * sizeof(double), sizeof v); o << (c ? " " : "") << v; }
                    o << (nc > 1 ? ")\n" : "\n");
                }
                o << ')';
                continue;
            }
            if (t.kind == Token::STRING) o << '"' << t.s << '"'; else o << t.s;
        }
        o << ";\n";
    };
    printDict = [&](const Dict& d, int ind) { for (auto& [k, e] : d.entries) printEntry(k, e, ind); };
    o << "internalField   "; list(internal); o << ";\n\nboundaryField\n{\n";
    for (size_t p = 0; p < patches.size(); ++p) {
        auto it = bc ? bc->find(patches[p].name) : decltype(bc->end())();
        if (!bc || it == bc->end()) {
            o << "    " << patches[p].name << "\n    {\n        type            calculated;\n        value           ";
            list(patchValues[p]); o << ";\n    }\n";
            continue;
        }
        const Dict& pd = it->second.dict; bool hadValue = false;
        o << "    " << patches[p].name << "\n    {\n";
        for (auto& [k, e] : pd.entries) {
            if (k == "value") {
                hadValue = true;
                if (it->second.type == "fixedValue") {   // the values the solver holds (OpenFOAM writes them: MRF walls carry Omega x r), uniform when they are
                    const std::vector<double>& v = patchValues[p];
                    bool same = v.size() >= size_t(nComp);
                    for (size_t i = size_t(nComp); same && i < v.size(); ++i) same = v[i] == v[i % size_t(nComp)];
                    if (same) {
                        o << "        value           uniform ";
                        if (nComp == 1) o << v[0]; else { o << '('; for (int c = 0; c < nComp; ++c) o << v[size_t(c)] << (c + 1 < nComp ? " " : ""); o << ')'; }
                        o << ";\n";
                    } else { o << "        value           "; list(v); o << ";\n"; }
                }
                continue;
            }
            printEntry(k, e, 8);
        }
        if (hadValue && it->second.type != "fixedValue") { o << "        value           "; list(patchValues[p]); o << ";\n"; }
        o << "    }\n";
    }
    o << "}\n";
}

} // namespace gf
