#pragma once
#include <stdint.h>

#define D_IN 7
#define D_LDA 4

static const float PP_MU[7]={814.50873,657.30121,507.49072,200.24416,3.3923068,24.850578,0.81156194};
static const float PP_STD[7]={506.58832,326.2063,272.30032,30.9048,1.5723761,15.409152,0.022802433};
static const float PP_ALPHA_SQRT[7]={0.35663509,1.1597271,1.9563602,0.55932969,1.1622621,0.51279736,0.29951438};
static const float PP_W[28]={0.53242767,0.57861793,-1.1766596,-1.6091733,0.78498214,2.6166329,0.37763095,0.26594004,-1.5181355,-0.090167627,-0.070750907,0.051988881,0.45244062,-0.31599137,-1.1278317,-0.45519751,1.3539038,-2.6593163,0.22868086,0.57858723,-0.20426096,1.0469804,-2.1554697,0.30028829,0.13429175,0.90131825,-0.74821806,-0.043945946};

// x: puntero a features originales (float)
// y: buffer de salida de tamaño D_LDA
static inline void preprocess_project(const float *x, float *y){
    float z[D_IN];
    for (int j=0;j<D_IN;++j){
        float v = (x[j]-PP_MU[j]);
        if (PP_STD[j]!=0.0f) v/=PP_STD[j];
        v *= PP_ALPHA_SQRT[j];
        z[j]=v;
    }
    for (int k=0;k<D_LDA;++k){
        float acc=0.f;
        for (int j=0;j<D_IN;++j) acc += z[j]*PP_W[j*D_LDA + k];
        y[k]=acc;
    }
}
