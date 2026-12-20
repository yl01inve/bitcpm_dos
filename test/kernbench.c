#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define WB (1<<19)
#define XW 1024
#define TOTAL_MAC (long)50000000L
static signed char trit[4] = {0,1,-1,0};
int main(void){
    signed char *w=(signed char*)malloc(WB), *x=(signed char*)malloc(XW);
    unsigned char *w2=(unsigned char*)malloc(WB/4);
    FILE *f=fopen("KREF.TXT","w");
    int i; long r,reps; volatile long s=0; time_t t0,t1; clock_t c0,c1;
    if(!w||!x||!w2){printf("FAIL alloc\n");return 1;}
    for(i=0;i<WB;i++) w[i]=(signed char)((i%3)-1);
    for(i=0;i<XW;i++) x[i]=(signed char)((i%5)-2);
    for(i=0;i<WB/4;i++) w2[i]=(unsigned char)(i*7+3);
    reps=TOTAL_MAC/WB;
    printf("START reps=%ld macs=%ld\n",reps,(long)reps*WB); fflush(stdout);
    t0=time(0); c0=clock();
    for(r=0;r<reps;r++){ long base=(r*13)&(XW-1),j; signed long a=0;
        for(j=0;j<WB;j++) a+=(signed long)w[j]*x[(j+base)&(XW-1)]; s+=a; }
    t1=time(0); c1=clock();
    printf("int8dot wall=%lds cpu=%.2fs rate=%.3f M/s\n",(long)(t1-t0),(double)(c1-c0)/CLOCKS_PER_SEC,(double)reps*WB/((double)(c1-c0)/CLOCKS_PER_SEC)/1e6); fflush(stdout);
    fprintf(f,"int8dot %.3f M/s\n",(double)reps*WB/((double)(c1-c0)/CLOCKS_PER_SEC)/1e6); fflush(f);
    t0=time(0); c0=clock();
    for(r=0;r<reps;r++){ signed long a=0; long b;
        for(b=0;b<WB/4;b++){ unsigned q=w2[b]; long k=b*4;
            a+=(signed long)trit[q&3]*x[(k+0)&(XW-1)];
            a+=(signed long)trit[(q>>2)&3]*x[(k+1)&(XW-1)];
            a+=(signed long)trit[(q>>4)&3]*x[(k+2)&(XW-1)];
            a+=(signed long)trit[(q>>6)&3]*x[(k+3)&(XW-1)]; }
        s+=a; }
    t1=time(0); c1=clock();
    printf("tq2dot wall=%lds cpu=%.2fs rate=%.3f M/s\n",(long)(t1-t0),(double)(c1-c0)/CLOCKS_PER_SEC,(double)reps*WB/((double)(c1-c0)/CLOCKS_PER_SEC)/1e6); fflush(stdout);
    fprintf(f,"tq2dot %.3f M/s\n",(double)reps*WB/((double)(c1-c0)/CLOCKS_PER_SEC)/1e6); fflush(f);
    fprintf(f,"DONE\n"); fclose(f); printf("DONE s=%ld\n",(long)s); fflush(stdout); return 0;
}
