#pragma once
#include <math.h>
#include <stdint.h>

#define SVM_N_CLASSES 5
#define SVM_N_FEATS 7

static const float SVM_W[35]={0.022400234,0.43244255,-0.18313505,0.41262931,-0.29396856,0.51318723,0.15909739,0.16799732,0.37905464,0.10703787,0.12284116,-0.73751247,0.26151317,0.086350828,-0.29064372,-1.2689333,3.2291353,-0.60217094,-1.4384692,-0.17290306,-0.11098491,-0.13506114,-1.0358553,-0.28199869,0.21951212,1.3343062,-0.11951011,-0.06011162,-0.019840576,3.6085489,-15.335419,-0.20709519,-2.9500096,0.24769224,0.031999577};
static const float SVM_B[5]={-0.81125653,-0.69362086,-0.16054682,-0.74035305,-27.321894};
static const int32_t SVM_CLASS_IDS[5]={0,1,2,3,4};

static inline int svm_predict(const float *x) {
    int best = 0; float best_s = -1e30f;
    for (int c=0; c<SVM_N_CLASSES; ++c) {
        float s = SVM_B[c];
        const float *w = &SVM_W[c*SVM_N_FEATS];
        for (int j=0; j<SVM_N_FEATS; ++j) s += w[j]*x[j];
        if (s > best_s) { best_s = s; best = c; }
    }
    return SVM_CLASS_IDS[best]; // devuelve ID; ver linear_svm_classes.txt
}
