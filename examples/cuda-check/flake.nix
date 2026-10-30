{
  description = "shukka example: build and run a tiny CUDA program on the instance";

  # Pinned to the nixpkgs revision of the first live run.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/e62746b0b472753ef019baceab6f1e2e52014980";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; config.allowUnfree = true; };
      # 12.4 is gone from nixpkgs; 12.8 needs a host driver that supports
      # CUDA 12.8 (570+), so run with --min-cuda 12.8. The default (13.x)
      # needs an even newer driver.
      cuda = pkgs.cudaPackages_12_8;
      vecadd = cuda.backendStdenv.mkDerivation {
        pname = "vecadd";
        version = "0.1";
        src = ./vecadd.cu;
        dontUnpack = true;
        # autoAddDriverRunpath puts /run/opengl-driver/lib on the RUNPATH,
        # where the shukka bootstrap links the container's libcuda.
        nativeBuildInputs = [ cuda.cuda_nvcc pkgs.autoAddDriverRunpath ];
        buildInputs = [ cuda.cuda_cudart ];
        buildPhase = ''
          nvcc -O2 -o vecadd $src \
            -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_86,code=sm_86 \
            -gencode arch=compute_89,code=sm_89 \
            -gencode arch=compute_89,code=compute_89
        '';
        installPhase = "install -Dm755 vecadd $out/bin/vecadd";
      };
      app = pkgs.writeShellScript "cuda-check" ''
        set -o pipefail
        out=''${SHUKKA_OUT:-.}
        ${vecadd}/bin/vecadd 2>&1 | tee "$out/cuda-check.txt"
      '';
    in {
      packages.${system}.default = vecadd;
      apps.${system}.default = { type = "app"; program = "${app}"; };

      # `shukka run --job ./examples/cuda-check#cuda-check`: what the job
      # needs. What to pay for it is your own policy file.
      shukkaJobs.cuda-check = {
        app = "default";
        gpu = {
          minVram = 8;
          minCuda = 12.8;  # cudaPackages_12_8 above
          # The binary has code for sm_75, sm_86 and sm_89.
          models = [ "RTX_2080_Ti" "RTX_3060" "RTX_3070" "RTX_3080" "RTX_3090"
                     "RTX_4060_Ti" "RTX_4070" "RTX_4080" "RTX_4090" "A10" "L4" ];
        };
        disk = 30;
        maxDuration = "30m";
      };
    };
}
