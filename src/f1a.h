// Farassat 1A (FW-H) on the GPU: a port of the Python F1ASolver.
//
// Loading source L = p n (+ rho u (u_n - v_n) if permeable). The solver time-differentiates the whole
// vector L, so dL/dt . r = pdot (n . r) + p (ndot . r). The second part is the surface-normal-variation
// (TDNV) term of the "Modified Formulation 1A", Tao et al., arXiv:2606.07081, Eq. 11.
//
// All arrays are in the precision selected by F1AConfig::use_float (double unless set). Frame arrays are
// (frames, faces[, 3]) row-major and may live in host or device memory.
// Usage: create -> [frame_extrema over all frames, for moving surfaces without rigid rotation; may be
//        skipped when has_response_delay = 0] -> push consecutive frame blocks -> finish -> destroy.
#pragma once

extern "C" {

struct F1AConfig {
    int use_float;           // 0: double, 1: float
    int permeable;           // needs fluid velocity in every frame
    int moving;              // moving-surface formulation
    int uniform;             // fixed surfaces only: constant-offset deposition for uniform source times
    int adjust_time_step;    // 1: backward Euler, 0: BDF2 after two samples
    int rigid_rotation;      // moving only: geometry from omega; otherwise supplied per frame
    int has_response_delay;  // 0: physical delay r/c
    int faces, observers, times;
    int block_capacity;      // largest frame count passed to push/frame_extrema
    int window;              // observer bins held on the GPU; 0: all `times` bins (use finish).
                             // Smaller: a ring buffer emptied with drain; must cover the largest delay in
                             // samples plus the frames pushed between two drains.
    double density, sound_speed, response_delay;
    double omega[3], rotation_center[3], rotation_reference_time;
    double uniform_spacing, uniform_epsilon;
};

typedef struct F1AState F1AState;

// centers, normals: (faces,3); areas: (faces); times, query_times: (times); observers: (observers,3).
F1AState* f1a_create(const F1AConfig* config, const void* centers, const void* normals, const void* areas,
                     const void* times, const void* query_times, const void* observers);
// Distance range pass for per-frame geometry. centers: (count,faces,3).
int f1a_frame_extrema(F1AState* state, int count, const void* centers);
// Next `count` frames. velocity only if permeable; the geometry arrays only for moving && !rigid_rotation
// (face_areas may be null: reference areas are used).
int f1a_push(F1AState* state, int count, const void* pressure, const void* velocity, const void* face_centers,
             const void* face_normals, const void* face_areas, const void* surface_velocity,
             const void* surface_acceleration);
// Traces accumulated from the frames pushed so far (may be called repeatedly).
// thickness, loading: (observers,times) host arrays, WITHOUT the 1/(4 pi) factor.
// maximum_delay: (observers) host array; NaN if frame_extrema was skipped.
int f1a_finish(F1AState* state, void* thickness, void* loading, void* maximum_delay);
// Move observer bins [drained, end) to the host and free their ring slots. Bins below (frames pushed - 1)
// can no longer change, since sound from later frames arrives later; end = frames pushed takes the last one
// too, at the end of a run. thickness, loading: (observers, end - drained) host arrays, without 1/(4 pi).
int f1a_drain(F1AState* state, int end, void* thickness, void* loading);
void f1a_destroy(F1AState* state);
const char* f1a_last_error(void);
}
