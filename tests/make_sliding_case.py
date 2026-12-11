#!/usr/bin/env python3
"""Write a small polar-mesh case with an inner rotating zone, for the PIMPLE / moving-mesh / NCC tests.

  make_sliding_case.py DIR [--mode moving|static|mrf] [--u 0 0 -1] [--dt 1e-4] [--steps 20] [--omega 100]
                           [--ntheta 48] [--ddt Euler|backward] [--walls free|blade]

Domain: r in [0.04, 0.3], z in [-0.2, 0.2]; rotatingZone: r < 0.18, |z| < 0.08.
--walls free : every outer boundary prescribes the uniform velocity --u, the inner cylinder is zero-gradient;
               the exact solution is that uniform flow, so any deviation is discretisation error of the coupling.
--walls blade: the inner cylinder is a no-slip wall carrying a bump (non-axisymmetric), inlet/outlet open.
"""
import argparse, math, os

ap = argparse.ArgumentParser()
ap.add_argument('dir'); ap.add_argument('--mode', default='moving'); ap.add_argument('--u', nargs=3, type=float, default=[0, 0, -1])
ap.add_argument('--dt', type=float, default=1e-4); ap.add_argument('--steps', type=int, default=20); ap.add_argument('--omega', type=float, default=100)
ap.add_argument('--split-shaft', action='store_true', help='patch blade only inside the rotating zone; the rest is wall patch shaft')
ap.add_argument('--ntheta', type=int, default=48); ap.add_argument('--ddt', default='Euler'); ap.add_argument('--walls', default='free')
a = ap.parse_args()

def lin(x0, x1, n): return [x0 + (x1 - x0) * i / n for i in range(n + 1)]
R = lin(0.04, 0.18, 7) + lin(0.18, 0.30, 5)[1:]
Z = lin(-0.2, -0.08, 5) + lin(-0.08, 0.08, 8)[1:] + lin(0.08, 0.2, 5)[1:]
nr, nt, nz = len(R) - 1, a.ntheta, len(Z) - 1

def pid(i, j, k): return i + (nr + 1) * ((j % nt) + nt * k)
pts = []
for k in range(nz + 1):
    for j in range(nt):
        th = 2 * math.pi * j / nt
        for i in range(nr + 1):
            r = R[i]
            if a.walls == 'blade' and i == 0 and abs(Z[k]) < 0.05: r *= 1 + 0.2 * max(0, math.cos(2 * th))
            pts.append((r * math.cos(th), r * math.sin(th), Z[k]))
def cid(i, j, k): return i + nr * ((j % nt) + nt * k)
internal, bnd = [], {n: [] for n in ('outerRadial', 'outlet', 'inlet', 'blade')}
for k in range(nz):
    for j in range(nt):
        for i in range(nr):
            c = cid(i, j, k)
            # faces ordered so that the normal points out of cell c (+r, +theta, +z)
            fr = [pid(i+1, j, k), pid(i+1, j+1, k), pid(i+1, j+1, k+1), pid(i+1, j, k+1)]
            ft = [pid(i, j+1, k), pid(i, j+1, k+1), pid(i+1, j+1, k+1), pid(i+1, j+1, k)]
            fz = [pid(i, j, k+1), pid(i+1, j, k+1), pid(i+1, j+1, k+1), pid(i, j+1, k+1)]
            if i < nr - 1: internal.append((c, cid(i+1, j, k), fr))
            else: bnd['outerRadial'].append((c, fr))
            n = cid(i, j+1, k)
            internal.append((c, n, ft) if c < n else (n, c, ft[::-1]))
            if k < nz - 1: internal.append((c, cid(i, j, k+1), fz))
            else: bnd['inlet'].append((c, fz))
            if i == 0: bnd['blade'].append((c, [pid(0, j, k), pid(0, j, k+1), pid(0, j+1, k+1), pid(0, j+1, k)]))
            if k == 0: bnd['outlet'].append((c, [pid(i, j, 0), pid(i, j+1, 0), pid(i+1, j+1, 0), pid(i+1, j, 0)]))
internal.sort(key=lambda f: (f[0], f[1]))
if a.split_shaft:
    nrt = nr * nt
    rotating_layer = lambda c: Z[c // nrt] >= -0.08 - 1e-9 and Z[c // nrt + 1] <= 0.08 + 1e-9
    bnd['shaft'] = [f for f in bnd['blade'] if not rotating_layer(f[0])]
    bnd['blade'] = [f for f in bnd['blade'] if rotating_layer(f[0])]

d = a.dir
for s in ('0', 'constant/polyMesh', 'system'): os.makedirs(f'{d}/{s}', exist_ok=True)
def write(path, cls, body, obj=None):
    with open(f'{d}/{path}', 'w') as f:
        f.write(f'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    object {obj or os.path.basename(path)};\n}}\n{body}\n')
def lst(items): return f'{len(items)}\n(\n' + '\n'.join(items) + '\n)'
faces = [f[2] for f in internal]; owner = [f[0] for f in internal]; neigh = [f[1] for f in internal]
boundary = []
for name, fs in bnd.items():
    boundary.append(f"{name}\n{{\n type {'wall' if name in ('blade', 'shaft') else 'patch'};\n nFaces {len(fs)};\n startFace {len(faces)};\n}}")
    for c, f in fs: faces.append(f); owner.append(c)
write('constant/polyMesh/points', 'vectorField', lst(['(%.17g %.17g %.17g)' % p for p in pts]))
write('constant/polyMesh/faces', 'faceList', lst(['4(%d %d %d %d)' % tuple(f) for f in faces]))
write('constant/polyMesh/owner', 'labelList', lst(list(map(str, owner))))
write('constant/polyMesh/neighbour', 'labelList', lst(list(map(str, neigh))))
write('constant/polyMesh/boundary', 'polyBoundaryMesh', lst(boundary))
zone = [cid(i, j, k) for k in range(nz) for j in range(nt) for i in range(nr)
        if R[i+1] <= 0.18 + 1e-9 and Z[k] >= -0.08 - 1e-9 and Z[k+1] <= 0.08 + 1e-9]
write('constant/polyMesh/cellZones', 'regIOobject', f'1\n(\nrotatingZone\n{{\n type cellZone;\n cellLabels List<label>\n{lst(list(map(str, zone)))};\n}}\n)')

U = '(%g %g %g)' % tuple(a.u)
def field(name, cls, dims, internal_, patches):
    if a.split_shaft: patches = {**patches, 'shaft': patches['blade']}
    body = f'dimensions {dims};\ninternalField uniform {internal_};\nboundaryField\n{{\n'
    body += ''.join(f' {p} {{ {v} }}\n' for p, v in patches.items()) + '}'
    write(f'0/{name}', cls, body)
fv = lambda v: f'type fixedValue; value uniform {v};'
zg = 'type zeroGradient;'
calc = lambda v: f'type calculated; value uniform {v};'
outer = ('outerRadial', 'outlet', 'inlet')
if a.walls == 'free':
    field('U', 'volVectorField', '[0 1 -1 0 0 0 0]', U, {**{p: fv(U) for p in outer}, 'blade': zg})
    field('p', 'volScalarField', '[0 2 -2 0 0 0 0]', '0', {'outerRadial': zg, 'inlet': zg, 'outlet': fv(0), 'blade': zg})
    wall_k, wall_w, wall_nut = zg, zg, calc(1e-5)
else:
    field('U', 'volVectorField', '[0 1 -1 0 0 0 0]', U, {'outerRadial': zg, 'inlet': fv(U), 'outlet': zg, 'blade': fv('(0 0 0)')})
    field('p', 'volScalarField', '[0 2 -2 0 0 0 0]', '0', {'outerRadial': fv(0), 'inlet': zg, 'outlet': fv(0), 'blade': zg})
    wall_k = 'type kLowReWallFunction; value uniform 0.01;'
    wall_w = 'type omegaWallFunction; value uniform 100;'
    wall_nut = 'type nutLowReWallFunction; value uniform 0;'
for name, val, wall, dims in (('k', 0.01, wall_k, '[0 2 -2 0 0 0 0]'), ('omega', 100, wall_w, '[0 0 -1 0 0 0 0]'), ('gammaInt', 1, zg, '[0 0 0 0 0 0 0]')):
    field(name, 'volScalarField', dims, val, {**{p: fv(val) for p in outer}, 'blade': wall})
field('nut', 'volScalarField', '[0 2 -1 0 0 0 0]', 1e-5, {**{p: calc(1e-5) for p in outer}, 'blade': wall_nut})

write('constant/transportProperties', 'dictionary', 'transportModel Newtonian;\nnu 1.5e-05;')
write('constant/turbulenceProperties', 'dictionary', 'simulationType RAS;\nRAS { RASModel kOmegaSSTGamma; turbulence on; printCoeffs off; }')
rot = f'origin (0 0 0); axis (0 0 1); omega {a.omega};'
if a.mode == 'moving':
    write('constant/dynamicMeshDict', 'dictionary', 'dynamicFvMesh dynamicMotionSolverFvMesh;\nmotionSolverLibs (fvMotionSolvers);\nmotionSolver solidBody;\n'
          f'cellZone rotatingZone;\nsolidBodyMotionFunction rotatingMotion;\nrotatingMotionCoeffs {{ {rot} }}')
write('constant/MRFProperties', 'dictionary', f"rotor {{ cellZone rotatingZone; active {'yes' if a.mode == 'mrf' else 'no'}; {rot} }}"
      if a.mode == 'mrf' else f"rotor {{ cellZone rotatingZone; origin (0 0 0); axis (0 0 1); omega {0 if a.mode == 'static' else a.omega}; }}")

write('system/controlDict', 'dictionary', f'application pimpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\nendTime {a.dt * a.steps:.12g};\n'
      f'deltaT {a.dt};\nwriteControl timeStep;\nwriteInterval {a.steps};\nwriteFormat ascii;\nwritePrecision 12;\ntimePrecision 10;')
write('system/fvSchemes', 'dictionary', f'''ddtSchemes {{ default {a.ddt}; }}
gradSchemes {{ default Gauss linear; grad(U) cellLimited Gauss linear 1; }}
divSchemes {{ default none; div(phi,U) Gauss linearUpwind grad(U); div(phi,k) Gauss upwind; div(phi,omega) Gauss upwind;
 div(phi,gammaInt) Gauss limitedLinear 1; div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear limited corrected 0.33; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default limited corrected 0.33; }}
wallDist {{ method meshWave; }}''')
write('system/fvSolution', 'dictionary', '''solvers
{
 p { solver GAMG; smoother DICGaussSeidel; tolerance 1e-10; relTol 0.01; }
 pFinal { solver GAMG; smoother DICGaussSeidel; tolerance 1e-10; relTol 0; }
 "(U|k|omega|gammaInt)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
 "(U|k|omega|gammaInt)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; }
}
PIMPLE { nOuterCorrectors 2; nCorrectors 2; nNonOrthogonalCorrectors 1; correctPhi yes; }
relaxationFactors { equations { ".*Final" 1; } }''')
print(f'{d}: {nr * nt * nz} cells, {len(zone)} in rotatingZone')
