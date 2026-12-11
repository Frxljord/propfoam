// Identical dumped pressure systems: AMGX versus native Chebyshev GAMG.
#include "../src/simple.cuh"
#include "../src/dumpref.hpp"
#include <amgx_c.h>
#include <chrono>
#include <numeric>
#include <cstdlib>
using namespace gf;
#ifdef GF_AMGX_FP32
using AmgxReal=float;
constexpr AMGX_Mode amgxMode=AMGX_mode_dFFI;
#else
using AmgxReal=double;
constexpr AMGX_Mode amgxMode=AMGX_mode_dDDI;
#endif
static void check(AMGX_RC rc) { if(rc != AMGX_RC_OK) { char s[4096]; AMGX_get_error_string(rc,s,sizeof(s)); throw std::runtime_error(s); } }
#define AX(x) check(x)
template<class F> double timed(F f) { cudaDeviceSynchronize(); auto t=std::chrono::steady_clock::now(); f(); cudaDeviceSynchronize(); return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count(); }
int main(int argc,char**argv) try {
 if(argc<4) { std::fprintf(stderr,"usage: bench_amgx CASE CONFIG ITER...\n"); return 2; }
 Mesh m; m.read(argv[1],"rotatingZone"); const int n=m.nCells;
 auto ctl=readCaseConfig(argv[1]).solP; ctl.smoother="Chebyshev"; ctl.chebyDegree=3; ctl.chebyRatio=10;
 ctl.tol=getenv("GF_AMGX_BENCH_TOL")?std::stod(getenv("GF_AMGX_BENCH_TOL")):1e-10; ctl.relTol=0; ctl.maxIter=2000;
 AX(AMGX_initialize()); AX(AMGX_initialize_plugins());
 AMGX_config_handle cfg; AX(AMGX_config_create_from_file(&cfg,argv[2]));
 AX(AMGX_config_add_parameters(&cfg,"config_version=2, main:convergence=ABSOLUTE, main:norm=L1"));
 AMGX_resources_handle rsc; AX(AMGX_resources_create_simple(&rsc,cfg));
 AMGX_matrix_handle a; AMGX_vector_handle rhs,x; AMGX_solver_handle s;
 AX(AMGX_matrix_create(&a,rsc,amgxMode)); AX(AMGX_vector_create(&rhs,rsc,amgxMode)); AX(AMGX_vector_create(&x,rsc,amgxMode)); AX(AMGX_solver_create(&s,rsc,amgxMode,cfg));
 std::vector<int> rows(n+1),cols; std::vector<AmgxReal> vals;
 for(int i=0;i<n;++i) rows[i+1]=rows[i]+1+m.rowStart[i+1]-m.rowStart[i];
 cols.resize(rows[n]); vals.resize(rows[n]);
 for(int i=0;i<n;++i) { cols[rows[i]]=i; for(int j=m.rowStart[i];j<m.rowStart[i+1];++j) cols[rows[i]+1+j-m.rowStart[i]]=m.colIdx[j]; }
 bool first=true; int fails=0;
 for(int arg=3;arg<argc;++arg) {
  DumpDir dump; if(!dump.open(std::string(argv[1])+"/dump/"+argv[arg])) return 2;
  auto d=dump.get("S.pEqn0.diag").v,b=dump.get("S.pEqn0.source").v,up=dump.get("S.pEqn0.upper").v,x0=dump.get("S.p_bc").v;
  if(d.size()!=size_t(n)||b.size()!=d.size()||x0.size()!=d.size()||up.size()!=size_t(m.nInternalFaces)) throw std::runtime_error("invalid dump");
  for(auto&p:m.patches) { auto ic=dump.get("S.pEqn0.ic."+p.name).v,bc=dump.get("S.pEqn0.bc."+p.name).v; if(ic.size()!=size_t(p.size)||bc.size()!=ic.size()) throw std::runtime_error("invalid boundary dump"); for(int j=0;j<p.size;++j) { d[m.owner[p.start+j]]+=ic[j]; b[m.owner[p.start+j]]+=bc[j]; } }
  // Pressure Laplacian is negative definite: negate both matrix and RHS for PCG.
  const double sign=d[0]<0?-1:1;
  std::vector<AmgxReal> signedB(b.begin(),b.end()),guess(x0.begin(),x0.end());
  double mean=std::accumulate(x0.begin(),x0.end(),0.0)/n,nf=0,initial=0;
  for(int i=0;i<n;++i) { double ax=d[i]*x0[i],sum=d[i]; vals[rows[i]]=sign*d[i]; for(int j=m.rowStart[i];j<m.rowStart[i+1];++j) { double v=up[m.nzFace[j]]; vals[rows[i]+1+j-m.rowStart[i]]=sign*v; ax+=v*x0[m.colIdx[j]]; sum+=v; } nf+=std::abs(ax-sum*mean)+std::abs(b[i]-sum*mean); initial+=std::abs(b[i]-ax); signedB[i]*=sign; }
  const double margin=getenv("GF_AMGX_BENCH_MARGIN")?std::stod(getenv("GF_AMGX_BENCH_MARGIN")):0.999;
  char params[256]; std::snprintf(params,sizeof params,"config_version=2, main:tolerance=%.17g",nf*ctl.tol*margin); AX(AMGX_config_add_parameters(&cfg,params));
  double setup=timed([&]{ if(first) { AX(AMGX_matrix_upload_all(a,n,rows[n],1,1,rows.data(),cols.data(),vals.data(),nullptr)); AX(AMGX_vector_bind(rhs,a)); AX(AMGX_vector_bind(x,a)); AX(AMGX_solver_setup(s,a)); } else { AX(AMGX_matrix_replace_coefficients(a,n,rows[n],vals.data(),nullptr)); AX(AMGX_solver_resetup(s,a)); } });
  first=false;
  double upload=timed([&]{ AX(AMGX_vector_upload(rhs,n,1,signedB.data())); AX(AMGX_vector_upload(x,n,1,guess.data())); });
  double solve=timed([&]{ AX(AMGX_solver_solve(s,rhs,x)); });
  std::vector<AmgxReal> result(n); AX(AMGX_vector_download(x,result.data())); int it; AMGX_SOLVE_STATUS status; AX(AMGX_solver_get_iterations_number(s,&it)); AX(AMGX_solver_get_status(s,&status));
  double residual=0; for(int i=0;i<n;++i) { double ax=d[i]*result[i]; for(int j=m.rowStart[i];j<m.rowStart[i+1];++j) ax+=up[m.nzFace[j]]*result[m.colIdx[j]]; residual+=std::abs(b[i]-ax); }
  OFSolvers native(m); DArray<double>D,U,B,X; D.upload(d); U.upload(up); B.upload(b); X.upload(x0); Perf perf;
  double nativeCold=timed([&]{perf=native.solve(D,U,nullptr,B,X,ctl);}); auto ref=X.download();
  X.upload(x0); double nativeWarm=timed([&]{perf=native.solve(D,U,nullptr,B,X,ctl);});
  double e=0,r=0; for(int i=0;i<n;++i) { e+=(result[i]-ref[i])*(result[i]-ref[i]); r+=ref[i]*ref[i]; }
  const double solutionError=std::sqrt(e/r);
  bool ok=status==AMGX_SOLVE_SUCCESS&&std::isfinite(residual)&&residual/(nf+1e-300)<ctl.tol&&perf.fin<ctl.tol&&std::isfinite(solutionError);
  if(ctl.tol<=1e-13) ok=ok&&solutionError<1e-6;
  fails+=!ok;
  std::printf("RESULT iter=%s setup_ms=%.6f upload_ms=%.6f solve_ms=%.6f cycles=%d status=%d initial_OF=%.9e final_OF=%.9e native_cold_ms=%.6f native_warm_ms=%.6f native_cycles=%d native_final=%.9e solution_relL2=%.9e %s\n",argv[arg],setup,upload,solve,it,int(status),initial/nf,residual/nf,nativeCold,nativeWarm,perf.iters,perf.fin,std::sqrt(e/r),ok?"PASS":"FAIL"); std::fflush(stdout);
 }
 AX(AMGX_solver_destroy(s)); AX(AMGX_vector_destroy(x)); AX(AMGX_vector_destroy(rhs)); AX(AMGX_matrix_destroy(a)); AX(AMGX_resources_destroy(rsc)); AX(AMGX_config_destroy(cfg)); AX(AMGX_finalize_plugins()); AX(AMGX_finalize()); return fails?1:0;
} catch(const std::exception&e) { std::fprintf(stderr,"%s\n",e.what()); return 2; }
