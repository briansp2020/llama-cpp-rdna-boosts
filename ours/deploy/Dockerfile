# Our production image: upstream llama.cpp + the rdna-boosts release + ours/*.patch, built for 2x R9700 (gfx1201).
# Run from a checkout of this branch (the build context is the ours/ directory, so its patches are the ones used):
#
#   docker build -t llama.cpp-rdna-ours -f ours/deploy/Dockerfile ours
#
# The rdna-boosts release is fetched at the pinned tag, not taken from this branch: the files outside ours/ may be
# a newer release when the branch has been synced.  The build stops if the patched source is not the tree recorded
# in the README.  GGML_NATIVE=ON tunes the CPU code for the machine that builds the image.
FROM rocm/dev-ubuntu-24.04:10.2.0-full AS build
ARG UPSTREAM=9c6a37dab2ee86d34a054ec69a984fc26c108d56
ARG RELEASE=v20-9c6a37dab-r665
ARG TREE=d777c9f8e639
ARG AMDGPU_TARGETS=gfx1201
ARG JOBS=
RUN apt-get update && apt-get install -y --no-install-recommends git cmake libssl-dev ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git clone -q --branch $RELEASE --depth 1 https://github.com/stew675/llama-cpp-rdna-boosts rdna-boosts
RUN git init -q llama.cpp && cd llama.cpp \
 && git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $UPSTREAM && git checkout -q FETCH_HEAD
COPY *.patch /src/ours/
RUN cd llama.cpp && bash ../rdna-boosts/scripts/apply-all.sh . ../rdna-boosts \
 && git -c user.name=ours -c user.email=ours@localhost am -q ../ours/*.patch \
 && t=$(git rev-parse HEAD^{tree}) && echo "patched tree $t" && case $t in $TREE*) ;; *) echo "want tree $TREE"; exit 1;; esac
RUN cmake -S llama.cpp -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=$AMDGPU_TARGETS -DCMAKE_BUILD_TYPE=Release \
      -DGGML_HIP_GRAPHS=ON -DGGML_NATIVE=ON -DGGML_CCACHE=OFF -DGGML_HIP_RCCL=1 -DGGML_CUDA_NCCL=ON \
      -DGGML_HIP_NO_VMM=ON -DGGML_HIP_MMQ_MFMA=ON -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_TESTS=OFF \
 && cmake --build build -j"${JOBS:-$(nproc)}" \
 && cmake --install build --prefix /stage/usr/local

FROM rocm/dev-ubuntu-24.04:10.2.0-full
RUN apt-get update && apt-get install -y --no-install-recommends curl python3 && rm -rf /var/lib/apt/lists/*
COPY --from=build /stage/usr/local /usr/local
RUN ldconfig
ENV LD_LIBRARY_PATH=/opt/rocm/lib
ENV PORT=8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -sf http://localhost:8080/health || exit 1
EXPOSE 8080
