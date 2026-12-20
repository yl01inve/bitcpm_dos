#include <stdio.h>
#include <stdlib.h>
int main(void){
    FILE*f=fopen("REF.TXT","w");
    size_t sizes[]={64,128,192,256,320,384,448,500,510};
    int n=sizeof(sizes)/sizeof(sizes[0]); int i;
    for(i=0;i<n;i++){
        size_t bytes=sizes[i]*1024u*1024u;
        char*p=(char*)malloc(bytes);
        if(!p){ printf("malloc %u MB FAIL\n",(unsigned)sizes[i]); fprintf(f,"FAIL %u\n",(unsigned)sizes[i]); fflush(f); break; }
        { size_t j; for(j=0;j<bytes;j+=4096) p[j]=(char)(j&0x7f); }
        printf("malloc+write %u MB OK\n",(unsigned)sizes[i]);
        fprintf(f,"OK %u\n",(unsigned)sizes[i]); fflush(f);
        free(p);
    }
    fprintf(f,"DONE\n"); fclose(f); printf("DONE\n"); return 0;
}
