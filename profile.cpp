// Reuse the project's exact pixel kernel. Build this diagnostic separately.
#define main original_renderer
#include "render.cpp"
#undef main
int main(int argc,char** argv) {
    if(argc!=3) return 2;
    int side=std::stoi(argv[1]), limit=std::stoi(argv[2]);
    #pragma omp parallel
    {
        long long steps=0, pixels=0;
        #pragma omp for schedule(runtime) nowait
        for(int i=0;i<side*side;++i) {
            steps+=escape_steps(i,side,limit);
            ++pixels;
        }
        #pragma omp critical
        std::cout<<omp_get_thread_num()<<","<<pixels<<","<<steps<<"\n";
    }
    return 0;
}
