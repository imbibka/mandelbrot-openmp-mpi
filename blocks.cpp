// Dynamic MPI row dispatch: one coordinator plus p-1 computing ranks.
#include <mpi.h>
#define main original_renderer
#include "render.cpp"
#undef main
int main(int argc,char** argv) {
    if(argc!=4) return 2;
    int side=std::stoi(argv[1]),limit=std::stoi(argv[2]),block=std::stoi(argv[3]);
    MPI_Init(&argc,&argv);
    int rank,p;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&p);
    if(p<2 || block<1) MPI_Abort(MPI_COMM_WORLD,2);
    std::vector<int> image(rank==0 ? side*side : 0), local(block*side);
    MPI_Barrier(MPI_COMM_WORLD);
    double start=MPI_Wtime();
    if(rank==0) {
        int next=0,active=0;
        std::vector<int> assigned(p);
        auto dispatch=[&](int worker) {
            int row=next<side ? next : -1;
            assigned[worker]=row;
            MPI_Send(&row,1,MPI_INT,worker,0,MPI_COMM_WORLD);
            if(row>=0) {next+=block; ++active;}
        };
        for(int w=1;w<p;++w) dispatch(w);
        while(active) {
            MPI_Status status;
            MPI_Probe(MPI_ANY_SOURCE,1,MPI_COMM_WORLD,&status);
            int w=status.MPI_SOURCE,row=assigned[w];
            int count=std::min(block,side-row)*side;
            MPI_Recv(image.data()+row*side,count,MPI_INT,w,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            --active;
            dispatch(w);
        }
        double elapsed=MPI_Wtime()-start;
        uint64_t hash=14695981039346656037ULL;
        for(int v:image) hash=(hash^uint64_t(v))*1099511628211ULL;
        std::cout<<"seconds="<<std::setprecision(9)<<elapsed<<" checksum="<<hash<<"\n";
    } else {
        while(true) {
            int row;
            MPI_Recv(&row,1,MPI_INT,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
            if(row<0) break;
            int count=std::min(block,side-row)*side;
            for(int j=0;j<count;++j) local[j]=escape_steps(row*side+j,side,limit);
            MPI_Send(local.data(),count,MPI_INT,0,1,MPI_COMM_WORLD);
        }
    }
    MPI_Finalize();
    return 0;
}
