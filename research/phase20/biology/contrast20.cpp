// The same molecule must supply both observations of the historical comparison.
#include "closest20.cpp"

extern "C" void contrast(int n, int width, int nt, const std::uint8_t* q,
    const std::uint8_t* x, const int* qcount, const int* xcount, const int* panel,
    const int* by_active, const int* index, const int* addr,
    const int* by_molecule, const int* weak, float* out) {
    #pragma omp parallel
    {
        int* label=new int[nt];
        std::fill(label,label+nt,-1);
        #pragma omp for schedule(dynamic,2)
        for (int i=0;i<n;i++) {
            const int* line=panel+i*width;
            for (int a=0;a<width;++a) label[line[a]]=a;
            for (int a=0;a<width;++a) {
                float* best=out+(std::size_t(i)*width+a)*width;
                for (int j=by_active[line[a]];j<by_active[line[a]+1];++j) {
                    int m=index[j],h=addr[m];
                    float sim=-1;
                    for(int k=by_molecule[m];k<by_molecule[m+1];++k) {
                        int b=label[weak[k]];
                        if(b<0)continue;
                        if(sim<0) {
                            int s=common(q+std::size_t(i)*256,x+std::size_t(h)*256);
                            int u=qcount[i]+xcount[h]-s;
                            sim=u>0?float(double(s)/u):0;
                        }
                        best[b]=std::max(best[b],sim);
                    }
                }
            }
            for(int a=0;a<width;++a)label[line[a]]=-1;
        }
        delete[] label;
    }
}
