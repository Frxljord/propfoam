// Single-GPU AMGX pressure backend, with independent OpenFOAM residual checks.
#pragma once
#include "simple.cuh"
#include <amgx_c.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <chrono>
#include <cstdlib>
#include <type_traits>
namespace gf {
template<class Real> class AmgxPressureT {
    static constexpr AMGX_Mode mode=std::is_same_v<Real,float>?AMGX_mode_dFFI:AMGX_mode_dDDI;
    AMGX_config_handle cfg{}; AMGX_resources_handle resources{};
    AMGX_matrix_handle matrix{}; AMGX_vector_handle rhs{},solution{}; AMGX_solver_handle solver{};
    OFSolvers& native;
    DArray<int> rows,cols,faces,starts,sortedCols;
    DArray<Real> values,signedB,convertedX;
    int n,nnz; bool ready=false,current=false;
    static void check(AMGX_RC rc) { if(rc!=AMGX_RC_OK) { char msg[4096]; AMGX_get_error_string(rc,msg,sizeof msg); throw std::runtime_error(msg); } }
public:
    double setupSeconds=0,solveSeconds=0; int setups=0,solves=0;
    bool timeStats=false;   // --timing: device-synchronised phase timers (a sync each; off otherwise)
    // GF_AMGX_RESETUP_EVERY=N: rebuild the AMG hierarchy (AMGX_solver_resetup) only on every N-th outer iteration.
    // Other outer iterations replace the coefficients and reuse the stale hierarchy as a preconditioner; the
    // true-residual check still guards every solve. N=1 (default) is the previous behaviour.
    int resetupEvery=1, outer=0, retries=0;   // retries: stale-hierarchy solves that were redone with a fresh hierarchy
    DArray<double> guess;                      // initial guess saved before a stale-hierarchy solve
    AmgxPressureT(const Mesh&m,OFSolvers&ofs,const std::string&path,const SolverCtl&ctl):native(ofs),n(m.nCells),nnz(n+2*m.nInternalFaces) {
        if(ctl.minIter!=0||ctl.maxIter<1) throw std::runtime_error("AMGX adapter requires pressure minIter=0 and maxIter>0");
        check(AMGX_initialize()); check(AMGX_initialize_plugins());
        check(AMGX_config_create_from_file(&cfg,path.c_str()));
        std::printf("AMGX precision: FP%zu matrix and vectors; FP64 CFD fields and true residuals\n",sizeof(Real)*8);
        // Stop on the same unnormalised L1 threshold as OpenFOAM, updated per RHS.
        check(AMGX_config_add_parameters(&cfg,"config_version=2, main:convergence=ABSOLUTE, main:norm=L1"));
        if(const char* e=std::getenv("GF_AMGX_RESETUP_EVERY")) { resetupEvery=std::atoi(e); if(resetupEvery<1) throw std::runtime_error("GF_AMGX_RESETUP_EVERY must be >= 1"); }
        char params[128]; std::snprintf(params,sizeof params,"config_version=2, main:max_iters=%d",ctl.maxIter);
        check(AMGX_config_add_parameters(&cfg,params));
        check(AMGX_resources_create_simple(&resources,cfg));
        check(AMGX_matrix_create(&matrix,resources,mode));
        check(AMGX_vector_create(&rhs,resources,mode));
        check(AMGX_vector_create(&solution,resources,mode));
        check(AMGX_solver_create(&solver,resources,mode,cfg));
        pattern(m);
    }
    // new face addressing (moving mesh): fresh AMGX matrix and solver, full setup at the next solve
    void rebind(const Mesh&m) {
        AMGX_solver_destroy(solver); AMGX_vector_destroy(solution); AMGX_vector_destroy(rhs); AMGX_matrix_destroy(matrix);
        check(AMGX_matrix_create(&matrix,resources,mode));
        check(AMGX_vector_create(&rhs,resources,mode));
        check(AMGX_vector_create(&solution,resources,mode));
        check(AMGX_solver_create(&solver,resources,mode,cfg));
        ready=current=false; nnz=n+2*m.nInternalFaces; pattern(m);
    }
    // the same pattern built on the device from the device mesh (moving mesh on the GPU)
    void rebind(const DM&m) {
        AMGX_solver_destroy(solver); AMGX_vector_destroy(solution); AMGX_vector_destroy(rhs); AMGX_matrix_destroy(matrix);
        check(AMGX_matrix_create(&matrix,resources,mode));
        check(AMGX_vector_create(&rhs,resources,mode));
        check(AMGX_vector_create(&solution,resources,mode));
        check(AMGX_solver_create(&solver,resources,mode,cfg));
        ready=current=false;
        const int nOff=2*m.nI;
        faces.alloc(nOff); sortedCols.alloc(nOff); rows.alloc(n+1);
        const int *row=m.rowStart,*col=m.colIdx,*nz=m.nzFace;
        int *sc=sortedCols.p,*sf=faces.p,*rp=rows.p;
        forEach(n,[=] __device__(long i){
            const int s=row[i],e=row[i+1];
            for(int a=s;a<e;++a) { const int c=col[a],f=nz[a]; int j=a-1; while(j>=s&&sc[j]>c) { sc[j+1]=sc[j]; sf[j+1]=sf[j]; --j; } sc[j+1]=c; sf[j+1]=f; }
            int u=1; for(int a=s;a<e;++a) u+= a==s||sc[a]!=sc[a-1];
            rp[i]=u;
        });
        forEach(1,[=,count=n] __device__(long){ rp[count]=0; });
        thrust::exclusive_scan(thrust::cuda::par.on(curStream()),rows.p,rows.p+n+1,rows.p);
        CK(cudaMemcpy(&nnz,rows.p+n,sizeof(int),cudaMemcpyDeviceToHost));
        cols.alloc(nnz); starts.alloc(nnz+1); values.alloc(nnz);
        int *ci=cols.p,*es=starts.p; const int total=nnz;
        forEach(n,[=] __device__(long i){
            const int s=row[i],e=row[i+1]; int k=rp[i]; ci[k]=int(i); es[k]=s;
            for(int a=s;a<e;++a) if(a==s||sc[a]!=sc[a-1]) { ++k; ci[k]=sc[a]; es[k]=a; }
        });
        forEach(1,[=] __device__(long){ es[total]=nOff; });
        CK(cudaStreamSynchronize(curStream()));
    }
    // CSR with the diagonal first in each row; faces joining the same two cells (non-conformal coupling)
    // share one entry: entry e sums the faces faces[starts[e] .. starts[e+1])
    void pattern(const Mesh&m) {
        std::vector<int> rp(n+1),ci,fs,es;
        ci.reserve(nnz); fs.reserve(nnz); es.reserve(nnz+1);
        std::vector<std::pair<int,int>> row;
        for(int i=0;i<n;++i) {
            rp[i]=int(ci.size()); ci.push_back(i); es.push_back(int(fs.size()));
            row.clear(); for(int j=m.rowStart[i];j<m.rowStart[i+1];++j) row.push_back({m.colIdx[j],m.nzFace[j]});
            std::stable_sort(row.begin(),row.end(),[](auto&a,auto&b){return a.first<b.first;});
            for(size_t k=0;k<row.size();++k) { if(!k||row[k].first!=row[k-1].first) { ci.push_back(row[k].first); es.push_back(int(fs.size())); } fs.push_back(row[k].second); }
        }
        rp[n]=int(ci.size()); es.push_back(int(fs.size())); nnz=int(ci.size());
        rows.upload(rp); cols.upload(ci); faces.upload(fs); starts.upload(es);
        values.alloc(nnz); signedB.alloc(n);
        if constexpr(std::is_same_v<Real,float>) convertedX.alloc(n);
    }
    ~AmgxPressureT() { AMGX_solver_destroy(solver); AMGX_vector_destroy(solution); AMGX_vector_destroy(rhs); AMGX_matrix_destroy(matrix); AMGX_resources_destroy(resources); AMGX_config_destroy(cfg); AMGX_finalize_plugins(); AMGX_finalize(); }
    Perf solve(const double*d,const double*up,const double*b,double*x,const SolverCtl&ctl,bool reuse) {
        if(ctl.minIter!=0) throw std::runtime_error("AMGX adapter requires pressure minIter=0");
        if(!reuse) { current=false; ++outer; }
        const auto a=view(native.addr(),d,up,nullptr);
        native.normFactor(a,b,x,native.Apsi,native.r); auto sums=native.scal.download();
        const double nf=sums[1]+1e-300,init=sums[2]/nf;
        if(init<ctl.tol) return {init,init,0};
        // Both tolerances use the fixed initial OpenFOAM normalisation factor.
        const double target=std::max(ctl.tol,ctl.relTol*init);
        char params[256]; std::snprintf(params,sizeof params,"config_version=2, main:tolerance=%.17g",nf*target*0.999);
        check(AMGX_config_add_parameters(&cfg,params));
        const bool refresh=!current;
        int* rp=rows.p; int* fs=faces.p; int* rs=starts.p; Real* vv=values.p; Real* bb=signedB.p;
        const double* solveRhs=b;
#ifdef GF_AMGX_CORRECTION
        // Solve A delta = b-Ax in FP32, preserving the accumulated pressure in FP64.
        solveRhs=native.r.p;
#endif
        // sign from the first diagonal entry, read on the device (no host round trip)
        forEach(n,[=] __device__(long i){ const double sign=d[0]<0?-1:1; bb[i]=sign*solveRhs[i]; if(refresh) { vv[rp[i]]=sign*d[i]; for(int e=rp[i]+1;e<rp[i+1];++e) { double a=0; for(int j=rs[e];j<rs[e+1];++j) a+=up[fs[j]]; vv[e]=sign*a; } } });
        CK(cudaStreamSynchronize(curStream()));
        // A stale hierarchy (no resetup this outer iteration) may fail to converge. Then restore the initial guess,
        // rebuild the hierarchy and solve once more; a fresh hierarchy that fails is an error, as before.
        const bool resetupNow=(outer-1)%resetupEvery==0;
        const bool staleHierarchy=ready&&refresh&&!resetupNow;
        if(staleHierarchy) { guess.alloc(n); CK(cudaMemcpyAsync(guess.p,x,sizeof(double)*n,cudaMemcpyDeviceToDevice,curStream())); }
        for(bool retry=false;;retry=true) {
        if(retry) { CK(cudaMemcpyAsync(x,guess.p,sizeof(double)*n,cudaMemcpyDeviceToDevice,curStream())); CK(cudaStreamSynchronize(curStream())); }
        auto t=std::chrono::steady_clock::now();
        if(!ready) {
            check(AMGX_matrix_upload_all(matrix,n,nnz,1,1,rows,cols,values,nullptr));
            check(AMGX_vector_bind(rhs,matrix)); check(AMGX_vector_bind(solution,matrix)); check(AMGX_solver_setup(solver,matrix)); ready=true; ++setups;
        } else if(retry) {
            check(AMGX_solver_resetup(solver,matrix)); ++setups;
        } else if(refresh) {
            check(AMGX_matrix_replace_coefficients(matrix,n,nnz,values,nullptr));
            if(resetupNow) { check(AMGX_solver_resetup(solver,matrix)); ++setups; }
        }
        current=true;
        if(timeStats){ CK(cudaDeviceSynchronize()); setupSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); }
        t=std::chrono::steady_clock::now();
        Real* xx=nullptr;
        if constexpr(std::is_same_v<Real,float>) {
            xx=convertedX.p;
#ifdef GF_AMGX_CORRECTION
            forEach(n,[=] __device__(long i){xx[i]=0;});
#else
            forEach(n,[=] __device__(long i){xx[i]=Real(x[i]);});
#endif
            CK(cudaStreamSynchronize(curStream()));
        } else xx=x;
        check(AMGX_vector_upload(rhs,n,1,signedB)); check(AMGX_vector_upload(solution,n,1,xx));
        check(AMGX_solver_solve(solver,rhs,solution)); check(AMGX_vector_download(solution,xx));
        if constexpr(std::is_same_v<Real,float>) {
#ifdef GF_AMGX_CORRECTION
            forEach(n,[=] __device__(long i){x[i]+=double(xx[i]);});
#else
            forEach(n,[=] __device__(long i){x[i]=double(xx[i]);});
#endif
        }
        if(timeStats){ CK(cudaDeviceSynchronize()); solveSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); } ++solves;
        int it; AMGX_SOLVE_STATUS status; check(AMGX_solver_get_iterations_number(solver,&it)); check(AMGX_solver_get_status(solver,&status));
        lduResidual(a,x,b,native.r); const double* r=native.r;
        devSum<1>(n,[=] __device__(long i,double*v){v[0]+=fabs(r[i]);},native.scal);
        const double fin=native.scal.download()[0]/nf;
        if(status!=AMGX_SOLVE_SUCCESS||!std::isfinite(fin)||!(fin<target)) {
            if(staleHierarchy&&!retry) { ++retries; continue; }
            char msg[256]; std::snprintf(msg,sizeof msg,"AMGX did not meet OpenFOAM pressure tolerance: status=%d true_residual=%.9e target=%.9e",int(status),fin,target);
            throw std::runtime_error(msg);
        }
        return {init,fin,it};
        }
    }
};
#ifdef GF_AMGX_FP32
using AmgxPressure=AmgxPressureT<float>;
#else
using AmgxPressure=AmgxPressureT<double>;
#endif
}
