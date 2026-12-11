// gfNccExport: rotate a non-conformally coupled case through N positions with OpenFOAM-13's own mesh mover
// and NCC stitcher, and write for each position what gpufoam needs:
//   every face of the interface patches (original, non-conformal cyclic, non-conformal error) with OF13's
//   area vector, centre, mesh flux, interpolation weight, delta coefficients and correction vector;
//   the same for every other face whose geometry the stitcher changed (faces sharing an edge with the
//   interface are corrected so that the cells stay closed).
// deltaT must be 1: the mesh flux then is the volume swept in one step.
#include "argList.H"
#include "Time.H"
#include "fvMesh.H"
#include "surfaceFields.H"
#include "nonConformalFvPatch.H"
#include "nonConformalCoupledFvPatch.H"
#include "nonConformalCyclicFvPatch.H"

// interface patches that are written per position: original (uncovered area), error, and the owner side of
// each non-conformal couple (the other side is its mirror image)
static bool perPosition(const Foam::fvPatch& p)
{
    using namespace Foam;
    if (isA<nonConformalCyclicFvPatch>(p)) return refCast<const nonConformalCyclicFvPatch>(p).owner();
    return isA<nonConformalFvPatch>(p) || p.name() == "nonCouple1" || p.name() == "nonCouple2";
}
#include "OSspecific.H"
#include <cstdio>
#include <cstdint>

using namespace Foam;

static void put(FILE* f, const void* p, size_t n) { if (fwrite(p, 1, n, f) != n) { FatalErrorInFunction << "write failed" << exit(FatalError); } }
static void putInt(FILE* f, int32_t v) { put(f, &v, 4); }
static void putD(FILE* f, double v) { put(f, &v, 8); }

int main(int argc, char *argv[])
{
    argList::addOption("nSteps", "label", "number of positions");
    argList::addOption("out", "dir", "output directory");
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    const label nSteps = args.optionRead<label>("nSteps");
    const fileName out(args.option("out"));
    mkDir(out);

    scalarField phi1;      // internal mesh flux of the first step
    label step = 0;
    while (step < nSteps && runTime.loop())
    {
        ++step;
        mesh.update();
        mesh.move();

        const surfaceScalarField& meshPhi = mesh.phi();
        const surfaceVectorField& Sf = mesh.Sf();
        const surfaceVectorField& Cf = mesh.Cf();
        const surfaceScalarField& w = mesh.weights();
        const surfaceScalarField& dc = mesh.deltaCoeffs();
        const surfaceScalarField& ndc = mesh.nonOrthDeltaCoeffs();
        const surfaceVectorField& cv = mesh.nonOrthCorrectionVectors();

        const scalarField& phiI = meshPhi.primitiveField();
        scalar drift = 0;
        if (step == 1)
        {
            phi1 = phiI;
            FILE* f = fopen((out/"meshPhiInternal.bin").c_str(), "wb");
            putInt(f, phiI.size());
            put(f, phiI.begin(), 8*phiI.size());
            // mesh flux of every other boundary patch (rotating walls); constant like the internal one
            label nOther = 0;
            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& p = mesh.boundary()[patchi];
                if (!isA<nonConformalFvPatch>(p) && p.name() != "nonCouple1" && p.name() != "nonCouple2") ++nOther;
            }
            putInt(f, nOther);
            forAll(mesh.boundary(), patchi)
            {
                const fvPatch& p = mesh.boundary()[patchi];
                if (isA<nonConformalFvPatch>(p) || p.name() == "nonCouple1" || p.name() == "nonCouple2") continue;
                putInt(f, p.name().size()); put(f, p.name().c_str(), p.name().size());
                putInt(f, p.size());
                for (label i = 0; i < p.size(); ++i) putD(f, meshPhi.boundaryField()[patchi][i]);
            }
            fclose(f);
        }
        else
        {
            forAll(phiI, i) drift = max(drift, mag(phiI[i] - phi1[i]));
        }

        char name[32];
        snprintf(name, sizeof name, "step%05d.bin", int(step));
        FILE* f = fopen((out/name).c_str(), "wb");
        label nPatches = 0;
        forAll(mesh.boundary(), patchi)
        {
            if (perPosition(mesh.boundary()[patchi])) ++nPatches;
        }
        putInt(f, nPatches);
        label nCoupled = 0, nError = 0;
        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& p = mesh.boundary()[patchi];
            const bool nc = isA<nonConformalFvPatch>(p);
            if (!perPosition(p)) continue;
            const bool coupled = isA<nonConformalCoupledFvPatch>(p);
            const word type = coupled ? word("coupled") : nc ? word("error") : word("orig");
            putInt(f, p.name().size()); put(f, p.name().c_str(), p.name().size());
            putInt(f, type.size()); put(f, type.c_str(), type.size());
            const label n = p.size();
            putInt(f, n);
            const labelUList& fc = p.faceCells();
            labelList nbr(n, -1);
            if (coupled)
            {
                const nonConformalCyclicFvPatch& c = refCast<const nonConformalCyclicFvPatch>(p);
                const labelUList& other = mesh.boundary()[c.nbrPatchIndex()].faceCells();
                forAll(nbr, i) nbr[i] = other[i];
                nCoupled += n;
            }
            else if (nc) nError += n;
            for (label i = 0; i < n; ++i)
            {
                putInt(f, fc[i]); putInt(f, nbr[i]);
                const vector S = Sf.boundaryField()[patchi][i], C = Cf.boundaryField()[patchi][i];
                const vector k = cv.boundaryField()[patchi][i];
                for (int d = 0; d < 3; ++d) putD(f, S[d]);
                for (int d = 0; d < 3; ++d) putD(f, C[d]);
                putD(f, meshPhi.boundaryField()[patchi][i]);
                putD(f, w.boundaryField()[patchi][i]);
                putD(f, dc.boundaryField()[patchi][i]);
                putD(f, ndc.boundaryField()[patchi][i]);
                for (int d = 0; d < 3; ++d) putD(f, k[d]);
            }
        }

        // other faces that differ from their purely geometric (poly mesh) area or centre
        const vectorField& polyS = mesh.faceAreas();
        const vectorField& polyC = mesh.faceCentres();
        DynamicList<label> changed;                 // poly face indices
        DynamicList<label> changedPatch;            // -1: internal
        auto differs = [&](const vector& S, const vector& C, const label facei)
        {
            const scalar a = mag(polyS[facei]);
            return mag(S - polyS[facei]) > 1e-12*a || mag(C - polyC[facei]) > 1e-12*::sqrt(a);
        };
        for (label facei = 0; facei < mesh.nInternalFaces(); ++facei)
        {
            if (differs(Sf[facei], Cf[facei], facei)) { changed.append(facei); changedPatch.append(-1); }
        }
        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& p = mesh.boundary()[patchi];
            if (isA<nonConformalFvPatch>(p) || p.name() == "nonCouple1" || p.name() == "nonCouple2") continue;
            const label start = mesh.boundaryMesh()[patchi].start();
            forAll(p, i)
            {
                if (differs(Sf.boundaryField()[patchi][i], Cf.boundaryField()[patchi][i], start + i))
                {
                    changed.append(start + i); changedPatch.append(patchi);
                }
            }
        }
        putInt(f, changed.size());
        forAll(changed, j)
        {
            const label facei = changed[j], patchi = changedPatch[j];
            const label i = patchi < 0 ? facei : facei - mesh.boundaryMesh()[patchi].start();
            #define AT(field) (patchi < 0 ? field[i] : field.boundaryField()[patchi][i])
            const vector S = AT(Sf), C = AT(Cf), k = AT(cv);
            putInt(f, facei); putInt(f, -1);
            for (int d = 0; d < 3; ++d) putD(f, S[d]);
            for (int d = 0; d < 3; ++d) putD(f, C[d]);
            putD(f, AT(meshPhi)); putD(f, AT(w)); putD(f, AT(dc)); putD(f, AT(ndc));
            for (int d = 0; d < 3; ++d) putD(f, k[d]);
            #undef AT
        }
        fclose(f);
        Info<< "gfNccExport: position " << step << "/" << nSteps << ": " << nCoupled << " coupled faces, "
            << nError << " error faces, " << changed.size() << " corrected faces, internal meshPhi drift " << drift << nl << endl;
    }
    return 0;
}
