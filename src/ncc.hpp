// ncc.hpp: solid-body rotation of a cellZone with OpenFOAM-13's non-conformal coupling (NCC).
// The rotor visits the same positions every revolution, so the interface geometry is computed once per
// position by OpenFOAM-13 itself (tools/gfNccExport runs its mesh mover and NCC stitcher) and cached.
// During the run gpufoam cycles through the cache: coupled faces become internal faces of the mesh, with
// OF13's area vectors, centres, mesh fluxes, weights, delta coefficients and non-orthogonality vectors;
// the uncovered ("nccWall*") and mesh-flux error ("nccError*") faces become boundary faces. All other
// geometry of the zone is a rigid rotation.
#pragma once
#include "mesh.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace gf {

struct Mover;

struct NccStats {
    int nCouples = 0;
    double sideArea = 0;          // area of one side of the interface
    double uncovered = 0;         // area left on the original patches / sideArea
    double seconds = 0;
};

// geometry of one face as OpenFOAM-13 computed it
struct FaceGeo { double S[3], C[3], swept, w, dc, ndc, k[3]; };

// Everything that is specific to one stored rotor position. The internal faces of the mesh at that position are
// the regular base faces, in order, with the coupled faces inserted at the (ascending) slots cSlot.
struct NccPosition {
    std::vector<int> cSlot, cOwn, cNei;
    std::vector<FaceGeo> cGeo;                         // oriented from cOwn
    std::vector<int> bCell;                            // interface boundary faces
    std::vector<FaceGeo> bGeo;
    std::vector<std::pair<std::string, int>> bGroups;  // patch name, size
    std::vector<int> corrSlot;                         // other faces whose geometry was corrected
    std::vector<FaceGeo> corrGeo;
};

class SlidingMesh {
public:
    // base: the conformal mesh as read; its zoneCell marks the rotating cells.
    void init(const Mesh& base, const V3& origin, const V3& axisOmega);

    // Make sure cacheDir holds all 360/degPerStep positions, running OpenFOAM-13 (docker image `image`)
    // if it does not. toolsDir: gpufoam/tools. Progress is printed.
    void preprocess(const std::string& cacheDir, double degPerStep, const std::string& toolsDir, const std::string& buildDir,
                    const std::string& image, bool force);

    // gpufoam's own mover (mover.cpp): positions are computed in memory when asked for, nothing is cached.
    // Used by default; preprocess() above is the OpenFOAM-13 route.
    void initMover(double degPerStep);
    bool ownMover() const { return bool(mover_); }
    const Mover* mover() const { return mover_.get(); }     // static data of that mover (mover.hpp)

    // Build the mesh at position `step` (rotor angle step*degPerStep; any integer) into `out`.
    void setPosition(long step, Mesh& out);

    // Stored positions are 1..nStored(), at angle file*degPerStep. A rotor with 180-degree symmetry stores only
    // half a turn: in the other half the mesh is the same with the rotor cells renumbered, relabelled(step),
    // so the solution has to be permuted by cellPerm()/facePerm() when that flag changes.
    int nStored() const { return nStored_; }
    int fileOf(long step) const { return int(((step - 1) % nStored_ + nStored_) % nStored_) + 1; }
    bool relabelled(long step) const { return symmetric_ && (((step - 1 - (fileOf(step) - 1)) / nStored_) & 1); }
    double angleOfFile(int file) const;
    NccPosition load(int file) const;
    const std::vector<int>& cellPerm() const { return cellPerm_; }   // involution on cells (identity outside the rotor)
    const std::vector<int>& facePerm() const { return facePerm_; }   // the same on base-mesh faces

    const Mesh& base() const { return base_; }
    const V3& origin() const { return origin_; }
    const V3& axis() const { return axis_; }
    const std::vector<int>& regular() const { return regular_; }
    const std::vector<char>& faceRotating() const { return faceRot_; }
    const std::vector<double>& sweptRegular() const { return sweptInternal_; }
    const std::vector<double>& sweptBoundary() const { return sweptBoundary_; }
    double interfaceArea() const;
    int nInterface() const { return int(iface_.size()); }

    // fvMesh::phi() of the current position for time step dt
    std::vector<double> meshFlux(double dt) const;

    // face index in the base mesh for each face of the current mesh; -1 for coupled / interface boundary faces
    const std::vector<int>& baseFace() const { return baseFace_; }
    NccStats stats;

private:
    Mesh base_;
    V3 origin_{0, 0, 0}, axis_{0, 0, 1};
    std::vector<int> iface_;              // base internal faces on the zone boundary
    std::vector<int> regular_;            // other base internal faces
    std::vector<char> faceRot_;           // per base face: moves with the zone
    std::vector<int> baseFace_;
    std::string cache_;
    std::shared_ptr<const Mover> mover_;
    NccPosition computePosition(int file) const;
    double degPerStep_ = 0; int nPos_ = 0, nStored_ = 0;
    bool symmetric_ = false;
    std::vector<int> cellPerm_, facePerm_;
    bool findSymmetry();
    std::vector<double> sweptInternal_, sweptBoundary_;   // swept volume per step: regular faces, base boundary faces
    std::vector<double> sweptNow_;                        // all faces of the current mesh
    V3 rotate(const V3& p, double angle, bool vector) const;
    void setStepAngle(double degPerStep);   // position count and rotor symmetry
    void writeSplitCase(const std::string& dir, double degPerStep, int nSteps) const;
    void loadSwept();
};

} // namespace gf
