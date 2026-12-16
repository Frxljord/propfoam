// foam_io.hpp: minimal OpenFOAM file reader/writer (ascii + binary, label=32, scalar=64).
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace gf {

struct Token {
    enum Kind { WORD, NUMBER, STRING, PUNCT, BLOB } kind = WORD;
    std::string s;      // WORD/STRING/NUMBER text, PUNCT char, BLOB element type
    double num = 0;     // NUMBER value
    std::string bytes;  // BLOB raw bytes
    long count = 0;     // BLOB element count
    bool isPunct(char c) const { return kind == PUNCT && s[0] == c; }
    bool isWord(const char* w) const { return kind == WORD && s == w; }
};

struct Dict;
struct Entry {
    std::vector<Token> tokens;      // primitive entry tokens (without ';')
    std::shared_ptr<Dict> dict;     // or sub-dictionary
    bool isDict() const { return bool(dict); }
    std::string text() const;         // the tokens joined by single spaces
};
struct Dict {
    std::vector<std::pair<std::string, Entry>> entries; // ordered
    const Entry* find(const std::string& k) const;     // exact key, then regex-ish "(a|b)" patterns
    const Dict& sub(const std::string& k) const;
    const Entry& at(const std::string& k) const;
    double scalar(const std::string& k) const;          // last numeric token
    double scalarOr(const std::string& k, double d) const;
    std::string word(const std::string& k) const;
    std::string wordOr(const std::string& k, const std::string& d) const;
    std::array<double, 3> vec(const std::string& k) const;
};

struct FoamFile {
    Dict header;
    bool binary = false;
    std::string data;   // whole file
    size_t bodyStart = 0;
};

FoamFile readFoamFile(const std::string& path);
Dict parseDictFile(const std::string& path);  // whole body as dict
Dict parsePlainDictFile(const std::string& path);  // the same for a file without FoamFile header

// polyMesh lists
std::vector<int32_t> readLabelList(const std::string& path);
std::vector<double> readPointField(const std::string& path);  // 3*N
void readFaceCompactList(const std::string& path, std::vector<int32_t>& offsets, std::vector<int32_t>& labels);

struct PatchInfo { std::string name, type; int nFaces = 0, startFace = 0; };
std::vector<PatchInfo> readBoundary(const std::string& path);
std::map<std::string, std::vector<int32_t>> readCellZones(const std::string& path);

// volume fields: values packed with nComp per element
struct PatchFieldData {
    std::string type;
    Dict dict;                    // full patch dict
    std::vector<double> value;    // "value" entry expanded to nFaces*nComp (empty if absent)
};
struct VolFieldData {
    int nComp = 1;
    std::vector<double> internal;
    std::map<std::string, PatchFieldData> patches;
};
// expand a uniform/nonuniform field entry to n elements
std::vector<double> fieldEntry(const Entry& e, long n, int nComp);
VolFieldData readVolField(const std::string& path, long nCells, const std::vector<PatchInfo>& patches, int nComp);

// ascii writer for checking in ParaView / OpenFOAM
void writeVolField(const std::string& path, const std::string& name, const std::string& cls, const std::string& dims,
                   int nComp, const std::vector<double>& internal,
                   const std::vector<PatchInfo>& patches, const std::vector<std::vector<double>>& patchValues,
                   const std::map<std::string, PatchFieldData>* bc = nullptr);
// bc != nullptr: keep each patch's original boundary-condition dictionary (type, inletValue, ...) and refresh only
// its "value" entry from patchValues (fixedValue keeps its original value); bc == nullptr: every patch "calculated".
} // namespace gf
