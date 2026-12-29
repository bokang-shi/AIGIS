#include "library22.cpp"
// Members of each group are stored in ascending row order for deterministic ties.
extern "C" void subgraph(int n,int layouts,int nt,const uint64_t* fp,const int32_t* count,
      const int32_t* eligible,const int32_t* owner,const int32_t* members,
      const int32_t* lo,const int32_t* hi,int32_t* peer,float* strength) {
    #pragma omp parallel for num_threads(nt) schedule(dynamic,24)
    for(int q=0;q<n;q++)if(eligible[q]){
        for(int g=0;g<layouts;g++){
            int pos=q*layouts+g;
            List contacts;
            for(int j=lo[pos];j<hi[pos];j++){
                int k=members[j];
                if(owner[q]!=owner[k])contacts.add(k,sim(fp,count,q,k));
            }
            for(int j=0;j<contacts.n;j++){
                peer[pos*D+j]=contacts.who[j];
                strength[pos*D+j]=contacts.score[j];
            }
        }
    }
}
