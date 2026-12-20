/* INEM. Stockage contigu W1, b1, W2, b2, par lignes.
   Les deux tailles utilisées sont 2-2-2 et 784-100-10. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <time.h>

enum { D=784, H=100, O=10 };
_Static_assert(sizeof(float)==4, "float32 requis");

static float sigmoid(float u) {
    return 1.0f / (1.0f + expf(-u));
}

/* Le même chemin de calcul sert à la validation, au test et au chronométrage. */
void forward(const float *w, const float *x, float *z, float *s, int d, int h, int o) {
    const float *b1 = w + h*d, *w2 = b1+h, *b2 = w2+o*h;
    for (int a=0; a<h; ++a) {
        float u = b1[a];
        for (int j=0; j<d; ++j) u += w[a*d+j]*x[j];
        z[a] = sigmoid(u);
    }
    for (int i=0; i<o; ++i) {
        float v = b2[i];
        for (int a=0; a<h; ++a) v += w2[i*h+a]*z[a];
        s[i] = sigmoid(v);
    }
}

/* Une correction en ligne. L'indicatrice (i==label) est la cible one-hot. */
void mlp_step(float *w, const float *x, int label, float eta, int d, int h, int o) {
    float z[H], s[O], out[O], hidden[H];
    float *b1 = w+h*d, *w2 = b1+h, *b2 = w2+o*h;
    forward(w, x, z, s, d, h, o);
    for (int i=0; i<o; ++i)
        out[i] = (s[i] - (i==label))*s[i]*(1-s[i]);
    for (int a=0; a<h; ++a) {
        float sum = 0;
        for (int i=0; i<o; ++i) sum += w2[i*h+a]*out[i];
        hidden[a] = z[a]*(1-z[a])*sum;
    }
    /* Les deux vecteurs de deltas sont prêts. W2 peut maintenant changer. */
    for (int i=0; i<o; ++i) {
        for (int a=0; a<h; ++a) w2[i*h+a] -= eta*out[i]*z[a];
        b2[i] -= eta*out[i];
    }
    for (int a=0; a<h; ++a) {
        for (int j=0; j<d; ++j) w[a*d+j] -= eta*hidden[a]*x[j];
        b1[a] -= eta*hidden[a];
    }
}

void normalize(const uint8_t *raw, float *x, int n) {
    for (int j=0; j<n*D; ++j) x[j] = raw[j]/255.0f;
}

void epoch(float *w, const float *x, const uint8_t *y, const int *order, int n, float eta) {
    for (int k=0; k<n; ++k) {
        int r = order[k];
        mlp_step(w, x+r*D, y[r], eta, D, H, O);
    }
}

/* Une seule traversée fournit prédictions et perte. En cas d'égalité, garder
   la première classe. Accumulation de la perte en double pour le bilan. */
double evaluate(const float *w, const float *x, const uint8_t *y, int n, uint8_t *pred) {
    float z[H], s[O];
    double loss = 0;
    for (int r=0; r<n; ++r) {
        forward(w, x+r*D, z, s, D, H, O);
        int best = 0;
        for (int i=0; i<O; ++i) {
            double e = s[i] - (i==y[r]);
            loss += e*e;
            if (s[i]>s[best]) best = i;
        }
        pred[r] = (uint8_t)best;
    }
    return loss/(2*n);
}

/* Quantification symétrique simulée. roundf éloigne les demis de zéro. */
static float maximum(const float *w, int n) {
    float m = 0;
    for (int j=0; j<n; ++j) if (fabsf(w[j])>m) m=fabsf(w[j]);
    return m;
}

float reconstruct(float value, float scale, int q) {
    float code = roundf(value/scale);
    if (code > q) code = q;
    if (code < -q) code = -q;
    return scale*code;
}

void quantize(float *w, int bits, int layer, float *scales) {
    float *matrix[] = {w, w+D*H+H};
    int count[] = {D*H, H*O};
    int q = (1 << (bits-1))-1;
    float m[] = {maximum(matrix[0], count[0]), maximum(matrix[1], count[1])};
    if (!layer) m[0] = m[1] = fmaxf(m[0], m[1]);
    for (int a=0; a<2; ++a) {
        scales[a] = m[a] == 0 ? 1 : m[a]/q;
        for (int j=0; j<count[a]; ++j)
            matrix[a][j] = reconstruct(matrix[a][j], scales[a], q);
    }
}

static int64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return -1;
    return (int64_t)t.tv_sec*1000000000 + t.tv_nsec;
}

/* Entrées normalisées avant l'appel. La somme consomme toutes les sorties. */
int64_t batch(const float *w, const float *x, int n, int k, double *checksum) {
    float z[H], s[O];
    double sum = 0;
    int64_t start = now_ns();
    for (int r=0; r<k; ++r) {
        forward(w, x+(r%n)*D, z, s, D, H, O);
        for (int i=0; i<O; ++i) sum += (i+1)*s[i];
    }
    int64_t end = now_ns();
    *checksum = sum;
    return start<0 || end<0 ? -1 : end-start;
}
