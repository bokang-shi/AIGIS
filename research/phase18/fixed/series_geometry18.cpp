// Top historical molecular neighbours for a row-major matrix of similarities.
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
struct Record { float score; int key; };
struct Greater {
 bool operator()(const Record& a,const Record& b) const {
   return a.score>b.score || (a.score==b.score && a.key<b.key);
 }
};
#if defined(_WIN32)
#define ENTRY extern "C" __declspec(dllexport)
#else
#define ENTRY extern "C"
#endif
ENTRY int top_dense(int rows,int n,int k,int threads,const float* values,int* keys,float* scores){
 if(rows<1||n<k||k<1||threads<1) return 1;
 int invalid=0;
 #pragma omp parallel num_threads(threads) reduction(+:invalid)
 {
   std::vector<Record> heap; heap.reserve(size_t(k)+1u);
   #pragma omp for schedule(static)
   for(int i=0;i<rows;i++){
     heap.clear();const float* v=values+size_t(i)*n;
     for(int j=0;j<n;++j){
       if(!std::isfinite(v[j]))++invalid;
       Record rec{v[j],j};
       if((int)heap.size()<k){
          heap.push_back(rec);std::push_heap(heap.begin(),heap.end(),Greater{});
       } else if(Greater{}(rec,heap.front())){
          std::pop_heap(heap.begin(),heap.end(),Greater{});
          heap.back()=rec;std::push_heap(heap.begin(),heap.end(),Greater{});
       }
     }
     std::sort(heap.begin(),heap.end(),Greater{});
     for(int j=0;j<k;++j){
       size_t t=size_t(i)*k+j;keys[t]=heap[j].key;scores[t]=heap[j].score;
     }
   }
 }
 return invalid;
}
