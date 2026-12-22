#!/usr/bin/env bash
set -euo pipefail

# Compile MOPAC_RS single-source Slang shaders into:
#   1) Vulkan SPIR-V 1.3 (../<name>.spv) validated against vulkan1.1
#   2) NVIDIA CUDA PTX (../ptx/<name>.ptx) with 8-byte StructuredBuffer ptrs
#   3) Shared Slang NVRTC prelude + per-kernel CUDA fallback bodies

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHADERS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PTX_DIR="${SHADERS_DIR}/ptx"

mkdir -p "${PTX_DIR}"

KERNELS=(
    "coulomb:mopac_coulomb_f64:spirv_1_3"
    "coulomb_fp32:mopac_coulomb_fp32:spirv_1_3"
    "core_repulsion:mopac_core_repulsion_f64:spirv_1_3"
    "orbital_grid:mopac_orbital_grid:spirv_1_3"
    "density_grid:mopac_density_grid:spirv_1_3"
)

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

for entry in "${KERNELS[@]}"; do
    IFS=":" read -r name cu_entry spv_profile <<< "${entry}"
    src="${SCRIPT_DIR}/${name}.slang"
    spv_out="${SHADERS_DIR}/${name}.spv"
    ptx_out="${PTX_DIR}/${name}.ptx"
    cu_tmp="${TMP_DIR}/${name}.cu"

    echo "[slangc] ${name}.slang -> SPIR-V (${spv_profile})"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -target spirv \
        -profile "${spv_profile}" \
        -fvk-use-gl-layout \
        -O3 \
        -entry main \
        -stage compute \
        -o "${spv_out}"

    if command -v spirv-val >/dev/null 2>&1; then
        spirv-val --target-env vulkan1.1 "${spv_out}"
    fi

    echo "[slangc] ${name}.slang -> CUDA PTX (${cu_entry})"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -D TARGET_CUDA=1 \
        -target ptx \
        -O3 \
        -Xnvrtc... -DSLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT -arch=compute_75 -X. \
        -entry "${cu_entry}" \
        -stage compute \
        -o "${ptx_out}"

    python3 - "${ptx_out}" <<'PY'
import sys
p = sys.argv[1]
with open(p, 'rb') as f:
    data = f.read().rstrip(b'\x00')
with open(p, 'wb') as f:
    f.write(data)
PY

    if [ -x /opt/cuda/bin/ptxas ]; then
        /opt/cuda/bin/ptxas -arch=sm_75 "${ptx_out}" -o "${TMP_DIR}/check.cubin"
    fi

    echo "[slangc] ${name}.slang -> CUDA RTC fallback body"
    slangc "${src}" \
        -I "${SCRIPT_DIR}" \
        -D TARGET_CUDA=1 \
        -target cuda \
        -O3 \
        -entry "${cu_entry}" \
        -stage compute \
        -o "${cu_tmp}"
done

# Extract shared Slang CUDA RTC prelude + minimal kernel bodies cleanly
python3 - "${SCRIPT_DIR}" "${TMP_DIR}" "${PTX_DIR}" "${KERNELS[@]}" <<'PY'
import sys, os

script_dir, tmp_dir, ptx_dir = sys.argv[1], sys.argv[2], sys.argv[3]
kernels = [k.split(':')[0] for k in sys.argv[4:]]

cleaned = {}
for name in kernels:
    with open(os.path.join(tmp_dir, f'{name}.cu'), 'r', encoding='utf-8') as f:
        s = f.read()
    marker = '#if SLANG_CUDA_RTC\n\n#else'
    i = s.find(marker)
    j = s.find('// Define SLANG_CUDA_ENABLE_HALF', i)
    assert i != -1 and j != -1, f"Unexpected CUDA prelude layout in {name}.cu"
    cleaned[name] = s[:i] + '#if SLANG_CUDA_RTC\n#endif\n' + s[j:]

end_marker = '} // namespace Slang_CUDA_WMMA\n#endif // #if (((__CUDACC_VER_MAJOR__ >=12)&&(__CUDACC_VER_MINOR__>=5)) || (CUDA_VERSION >= 12050))\n\n#endif\n'
first = cleaned[kernels[0]]
pos = first.find(end_marker)
assert pos != -1, "Could not find Slang prelude end marker"
split_idx = pos + len(end_marker)
prelude = first[:split_idx]

for name, s in cleaned.items():
    assert s[:split_idx] == prelude, f"Prelude mismatch in {name}.cu"
    body = s[split_idx:].replace(script_dir + '/', 'mopac_slang/')
    with open(os.path.join(ptx_dir, f'{name}.kernel.cu'), 'w', encoding='utf-8') as bf:
        bf.write(body)

print(f"Extracted {len(kernels)} MOPAC Slang CUDA kernel bodies cleanly (reusing versorc-math prelude).")
PY

ls -lh "${SHADERS_DIR}"/*.spv "${PTX_DIR}"
