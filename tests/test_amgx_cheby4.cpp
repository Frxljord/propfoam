// Validate fourth-kind smoothing against the analytic sine eigensystem of a
// tridiagonal SPD operator, using closed-form polynomial values, not recurrence.
#include <amgx_c.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <fstream>
#include <iterator>
static void check(AMGX_RC rc){if(rc!=AMGX_RC_OK) throw std::runtime_error("AMGX API error");}
int main(int argc,char**argv) try {
 if(argc!=2)return 2;
 // Generated coefficient JSON is independently read by the host oracle.
 std::ifstream in(argv[1]); int degree; std::vector<std::vector<double>> weights(17);
 while(in>>degree){weights[degree].resize(degree);for(auto&v:weights[degree])in>>v;}
 check(AMGX_initialize());int failures=0,cases=0;
 for(int n:{17,1031})for(int kind:{1,2})for(int order:{1,2,3,4,8,16})for(int repetitions:{1,2})for(bool zero:{false,true}) {
  std::ostringstream js;js<<"{\"config_version\":2,\"solver\":{\"solver\":\"CHEBYSHEV\",\"scope\":\"main\",\"preconditioner\":{\"solver\":\"NOSOLVER\"},\"chebyshev_kind\":"<<kind<<",\"chebyshev_polynomial_order\":"<<order<<",\"chebyshev_lambda_estimate_mode\":2,\"monitor_residual\":0,\"max_iters\":"<<repetitions<<"}}";
  AMGX_config_handle cfg;AMGX_resources_handle res;AMGX_matrix_handle a;AMGX_vector_handle b,x;AMGX_solver_handle s;
  check(AMGX_config_create(&cfg,js.str().c_str()));check(AMGX_resources_create_simple(&res,cfg));check(AMGX_matrix_create(&a,res,AMGX_mode_dDDI));check(AMGX_vector_create(&b,res,AMGX_mode_dDDI));check(AMGX_vector_create(&x,res,AMGX_mode_dDDI));check(AMGX_solver_create(&s,res,AMGX_mode_dDDI,cfg));
  std::vector<int> row(n+1),col;std::vector<double> val,rhs(n),initial(n),actual(n),expected(n);
  for(int i=0;i<n;++i){row[i]=col.size();if(i){col.push_back(i-1);val.push_back(-.9);}col.push_back(i);val.push_back(2);if(i+1<n){col.push_back(i+1);val.push_back(-.9);}rhs[i]=std::sin(.73*i)+.2;initial[i]=std::cos(.21*i)*.13;}row[n]=col.size();
  const double pi=std::acos(-1.0),normal=std::sqrt(2.0/(n+1));
  for(int k=1;k<=n;++k){double lambda=2-1.8*std::cos(pi*k/(n+1)),theta=std::acos(1-2*lambda/3.8),prev=1,poly=1,fb=0,fx=0;
   for(int j=1;j<=order;++j){double e=std::sin((j+.5)*theta)/std::sin(theta/2)/(2*j+1);poly-=(kind==2?weights[order][j-1]:1)*(prev-e);prev=e;}
   for(int i=0;i<n;++i){double q=normal*std::sin(pi*k*(i+1)/(n+1));fb+=q*rhs[i];fx+=q*(zero?0:initial[i]);}
   double coeff=fb/lambda+std::pow(poly,repetitions)*(fx-fb/lambda);
   for(int i=0;i<n;++i)expected[i]+=normal*std::sin(pi*k*(i+1)/(n+1))*coeff;
  }
  check(AMGX_matrix_upload_all(a,n,col.size(),1,1,row.data(),col.data(),val.data(),nullptr));check(AMGX_vector_bind(b,a));check(AMGX_vector_bind(x,a));check(AMGX_vector_upload(b,n,1,rhs.data()));check(AMGX_vector_upload(x,n,1,initial.data()));check(AMGX_solver_setup(s,a));check(zero?AMGX_solver_solve_with_0_initial_guess(s,b,x):AMGX_solver_solve(s,b,x));check(AMGX_vector_download(x,actual.data()));
  double err=0;for(int i=0;i<n;++i)err=std::fmax(err,std::abs(actual[i]-expected[i]));bool ok=std::isfinite(err)&&err<2e-12;failures+=!ok;++cases;std::printf("n=%d kind=%d degree=%d repeats=%d zero=%d max_error=%.3e %s\n",n,kind,order,repetitions,int(zero),err,ok?"PASS":"FAIL");
  check(AMGX_solver_destroy(s));check(AMGX_vector_destroy(x));check(AMGX_vector_destroy(b));check(AMGX_matrix_destroy(a));check(AMGX_resources_destroy(res));check(AMGX_config_destroy(cfg));
 }
 check(AMGX_finalize());std::printf("%d cases, %d failures\n",cases,failures);return failures?1:0;
}catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 2;}
