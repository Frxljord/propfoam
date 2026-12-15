// mesh.hpp: host-side polyMesh + finite-volume geometry, computed with OpenFOAM v2512's algorithms
// (primitiveMeshTools, basicFvGeometryScheme, fvPatch::delta, MRFZone::setMRFFaces, meshWave wall distance).
#pragma once
#include "foam_io.hpp"
#include "vec.hpp"

#include <array>
#include <string>
#include <vector>

namespace gf {

enum class PatchKind { Patch, Wall };

struct Patch {
    std::string name;
    PatchKind kind = PatchKind::Patch;
    int start = 0;   // first global face index
    int size = 0;
    int bstart = 0;  // offset into boundary-face arrays (start - nInternalFaces)
};

// Half-domain 180-degree rotational periodicity (periodic.cpp). The two patches are removed from the boundary
// and their overlaps become internal faces. A coupled face is stored in the frame of its owner cell: the
// neighbour's position is R(x) = offset + sign*x and its vector components are multiplied by sign.
struct Periodic {
    bool on = false;
    V3 sign{1, 1, 1}, offset{0, 0, 0};
    std::vector<int8_t> face;                    // per face: 1 = coupled periodic face
    struct Side { std::string name; int size = 0; std::vector<double> area; };
    Side a, b;                                   // the original patches
    struct Piece { int face, ia, ib; bool aOwner; double area; };
    std::vector<Piece> pieces;                   // coupled faces and the patch faces they came from
    double uncovered = 0;                        // unmatched fraction of the patch area
    V3 rotate(const V3& x) const { return {offset[0] + sign[0] * x[0], offset[1] + sign[1] * x[1], offset[2] + sign[2] * x[2]}; }
};

struct Mesh {
    int nCells = 0, nInternalFaces = 0, nFaces = 0, nPoints = 0;
    int nBFaces() const { return nFaces - nInternalFaces; }

    std::vector<double> points;                  // 3*nPoints
    std::vector<int32_t> faceOffsets, faceLabels;
    std::vector<int32_t> owner, neighbour;       // owner: nFaces, neighbour: nInternalFaces
    std::vector<Patch> patches;
    std::vector<int32_t> bfacePatch;             // patch id per boundary face

    // geometry (SoA, component-major: x[0..n), y[n..2n), z[2n..3n))
    std::vector<double> Cf, Sf, magSf;           // nFaces
    std::vector<double> C, V;                    // nCells
    std::vector<double> weights, deltaCoeffs, nonOrthDeltaCoeffs, corrVec; // nFaces (corrVec 3*nFaces)

    // cell -> faces CSR in increasing face index (internal + boundary), sign +1 owner / -1 neighbour
    std::vector<int32_t> cellFaceStart, cellFaces;

    // off-diagonal CSR (row = cell): column, face, isUpper(1: coefficient upper[f] in row owner)
    std::vector<int32_t> rowStart, colIdx, nzFace; std::vector<int8_t> nzUpper;

    // MRF (single zone)
    std::vector<int8_t> zoneCell;                // 1 if cell in rotating zone
    std::vector<int8_t> mrfFace;                 // per face: 0 none, 1 internal/included, 2 excluded

    // wall distance (meshWave emulation) and near-wall distance (nearWallDist)
    std::vector<double> y;                       // nCells
    std::vector<double> yB;                      // boundary faces (wall: 1e-15)
    std::vector<double> nearWallY;               // boundary faces (wall patches only, else 0)
    std::vector<double> nearWallYOF13;           // the same by the OpenFOAM-13 nearWallDist (post-processing only)
    // IDDES filter width (both invariant under rigid rotation), nCells:
    std::vector<double> hFace;                   // max |n_f & (Cf - C)| (maxDeltaxyz without deltaCoeff)
    std::vector<double> wallSpan;                // max - min of n_wall & Cf over the cell's faces (IDDESDelta)

    Periodic periodic;

    // zoneName empty: no rotating zone. wallDistance false: y, yB and nearWallY stay zero (potential flow).
    void read(const std::string& caseDir, const std::string& zoneName, bool wallDistance = true);
    // couple the patches named by a rotational entry of system/createNonConformalCouplesDict, if there is one
    void couplePeriodic(const std::string& caseDir);
    void computeGeometry();
    void buildAddressing();
    void computeWallDistance();
    void setMRF(const std::string& zoneName, const std::map<std::string, std::vector<int32_t>>& zones);
    int patchID(const std::string& n) const;
};

} // namespace gf
