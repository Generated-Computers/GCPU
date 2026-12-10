// GPU differential test: block-parallel sbx_encode_block vs expected ids (host build, itself == HF).
// corpus file: u32 count, then per text: u32 nbytes, bytes, u32 nids, ids.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include "sbx_tok_gpu.cuh"
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__global__ void enc_kernel(SbxTok T, const uint8_t *txt, const long *toff, const int *tlen, int ntext,
                           int32_t *ids, const long *ioff, int *nout, int32_t *tmp_all, int32_t *scr_all, long tmp_per, long scr_per) {
    extern __shared__ int sh[];
    int32_t *tmp = tmp_all + blockIdx.x * tmp_per, *scr = scr_all + blockIdx.x * scr_per;
    for (int k = blockIdx.x; k < ntext; k += gridDim.x) {
        int n = sbx_encode_block(T, txt + toff[k], tlen[k], tmp, ids + ioff[k], scr, sh);
        if (threadIdx.x == 0) nout[k] = n;
        __syncthreads();
    }
}

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> img(n); fread(img.data(), 1, n, f); fclose(f);
    uint8_t *dimg; CK(cudaMalloc(&dimg, n)); CK(cudaMemcpy(dimg, img.data(), n, cudaMemcpyHostToDevice));
    SbxTok T; if (sbx_tok_load_at(&T, img.data(), dimg, n) != 0) { printf("bad tables\n"); return 1; }  // pointers into device image
    f = fopen(argv[2], "rb"); uint32_t cnt; fread(&cnt, 4, 1, f);
    std::vector<uint8_t> txt; std::vector<long> toff, ioff; std::vector<int> tlen; std::vector<int32_t> exp; std::vector<int> nexp;
    int maxlen = 0;
    for (uint32_t k = 0; k < cnt; k++) {
        uint32_t nb; fread(&nb, 4, 1, f); toff.push_back(txt.size()); tlen.push_back(nb); maxlen = std::max(maxlen, (int)nb);
        size_t o = txt.size(); txt.resize(o + nb); fread(txt.data() + o, 1, nb, f);
        uint32_t ni; fread(&ni, 4, 1, f); ioff.push_back(exp.size()); nexp.push_back(ni);
        size_t q = exp.size(); exp.resize(q + std::max<uint32_t>(ni, nb) + 1); fread(exp.data() + q, 4, ni, f);
    }
    fclose(f);
    int G = argc > 3 ? atoi(argv[3]) : 216, B = argc > 4 ? atoi(argv[4]) : 128;
    long tmp_per = maxlen + 16, scr_per = 9L * maxlen + 2L * B + 64;
    uint8_t *dtxt; long *dtoff, *dioff; int *dtlen, *dnout; int32_t *dids, *dtmp, *dscr;
    CK(cudaMalloc(&dtxt, txt.size() + 1)); CK(cudaMemcpy(dtxt, txt.data(), txt.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dtoff, 8 * cnt)); CK(cudaMemcpy(dtoff, toff.data(), 8 * cnt, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dioff, 8 * cnt)); CK(cudaMemcpy(dioff, ioff.data(), 8 * cnt, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dtlen, 4 * cnt)); CK(cudaMemcpy(dtlen, tlen.data(), 4 * cnt, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dnout, 4 * cnt)); CK(cudaMalloc(&dids, 4 * exp.size()));
    CK(cudaMalloc(&dtmp, 4L * tmp_per * G)); CK(cudaMalloc(&dscr, 4L * scr_per * G));
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 4096));
    size_t shb = (3 * B + 4) * sizeof(int);
    enc_kernel<<<G, B, shb>>>(T, dtxt, dtoff, dtlen, cnt, dids, dioff, dnout, dtmp, dscr, tmp_per, scr_per);   // warm
    CK(cudaDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    enc_kernel<<<G, B, shb>>>(T, dtxt, dtoff, dtlen, cnt, dids, dioff, dnout, dtmp, dscr, tmp_per, scr_per);
    CK(cudaDeviceSynchronize());
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<int> nout(cnt); std::vector<int32_t> got(exp.size());
    CK(cudaMemcpy(nout.data(), dnout, 4 * cnt, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), dids, 4 * exp.size(), cudaMemcpyDeviceToHost));
    long bad = 0, ntok = 0;
    for (uint32_t k = 0; k < cnt; k++) {
        ntok += nexp[k];
        bool ok = nout[k] == nexp[k];
        for (int i = 0; ok && i < nexp[k]; i++) ok = got[ioff[k] + i] == exp[ioff[k] + i];
        if (!ok && ++bad <= 3) printf("mismatch text %u len %d: got %d ids, want %d\n", k, tlen[k], nout[k], nexp[k]);
    }
    printf("GPU exact %ld/%u texts, %ld tokens, %.1f MB in %.1f ms (%.1f MB/s, %.2f Mtok/s), grid %d x %d\n",
           (long)cnt - bad, cnt, ntok, txt.size() / 1e6, ms, txt.size() / 1e3 / ms, ntok / 1e3 / ms, G, B);
    return bad != 0;
}
