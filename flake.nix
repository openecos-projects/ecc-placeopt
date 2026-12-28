{
  description = "ecc-placeopt — Standalone C++20 physical placement, optimization, CTS, and routing engine for ECC";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/cbb5cf358f50aa6acc9efd6113b7bcfbc352cd73";
    flake-parts.url = "github:hercules-ci/flake-parts";
  };

  outputs = inputs@{ self, nixpkgs, flake-parts }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [ "x86_64-linux" "aarch64-linux" ];
      perSystem = { self', pkgs, system, ... }: let
        boost191 = pkgs.lib.fix (self:
          pkgs.callPackage "${pkgs.path}/pkgs/development/libraries/boost/generic.nix" {
            version = "1.91.0";
            src = pkgs.fetchurl {
              urls = [
                "https://archives.boost.io/release/1.91.0/source/boost_1_91_0.tar.bz2"
              ];
              sha256 = "de5e6b0e4913395c6bdfa90537febd9028ea4c0735d2cdb0cd9b45d5f51264f5";
            };
            boost-build = (pkgs.boost-build.override { useBoost = self; }).overrideAttrs (old: {
              patches = builtins.filter (
                p: !pkgs.lib.hasInfix "fix-clang-target" (toString p)
              ) (old.patches or [ ]);
            });
          });
        rawBuildInputs = with pkgs; [
          stdenv.cc.cc.lib
          boost191
          cairo
          eigen
          flex
          gflags
          glog
          gmp
          libunwind
          qhull
          spdlog
          tbb_2022
          tcl
          zlib
        ];
        rawNativeBuildInputs = with pkgs; [
          bison
          cmake
          flex
          ninja
          patchelf
          pkg-config
        ];

        mkEccPlaceopt = pkgs.lib.makeOverridable ({
          eccToolsPlaceoptDir ? null,
          eccToolsSourceDir ? null,
          enableOpenSta ? false,
          abcSource ? null,
          cuddPkg ? null,
          torchPkg ? pkgs.python3Packages.torch,
          enableCuda ? false,
          cudaArchitectures ? "89",
        }: pkgs.stdenv.mkDerivation {
          pname = "ecc-placeopt";
          version = "0.1.0-${self.shortRev or self.dirtyShortRev or "dev"}";

          src = with pkgs.lib.fileset; toSource {
            root = ./.;
            fileset = unions [
              ./CMakeLists.txt
              ./LICENSE
              ./NOTICE
              ./cmake
              ./thirdparty
              ./include
              ./src
              ./app
              ./tests
            ];
          };

          buildInputs = rawBuildInputs ++ [ torchPkg torchPkg.dev ];
          nativeBuildInputs = rawNativeBuildInputs;

          cmakeFlags = [
            "-DCMAKE_BUILD_TYPE=Release"
            "-DECC_PLACEOPT_GIT_COMMIT=${self.rev or self.dirtyRev or "nix"}"
            "-DECC_PLACEOPT_ENABLE_CUDA=${if enableCuda then "ON" else "OFF"}"
            "-DTorch_DIR=${torchPkg.dev}/share/cmake/Torch"
          ] ++ pkgs.lib.optionals enableCuda [
            "-DCMAKE_CUDA_ARCHITECTURES=${cudaArchitectures}"
          ] ++ pkgs.lib.optionals (eccToolsPlaceoptDir != null) [
            "-DEccToolsPlaceopt_DIR=${eccToolsPlaceoptDir}"
          ] ++ pkgs.lib.optionals (eccToolsSourceDir != null) [
            "-DECC_TOOLS_SOURCE_DIR=${eccToolsSourceDir}"
          ] ++ pkgs.lib.optionals (abcSource != null) [
            "-DECC_PLACEOPT_ABC_SOURCE_DIR=${abcSource}"
          ] ++ pkgs.lib.optionals (enableOpenSta && eccToolsSourceDir != null) [
            "-DIECO_ENABLE_OPENSTA=ON"
          ] ++ pkgs.lib.optionals (enableOpenSta && eccToolsSourceDir != null && cuddPkg != null) [
            "-DCUDD_DIR=${cuddPkg}"
          ];

          preConfigure = pkgs.lib.optionalString (eccToolsPlaceoptDir == null && eccToolsSourceDir == null) ''
            if [ -z "''${EccToolsPlaceopt_DIR:-}" ] && [ -z "''${ECC_TOOLS_SOURCE_DIR:-}" ]; then
              echo "error: pass eccToolsPlaceoptDir or eccToolsSourceDir via .override { ... }" >&2
              exit 1
            fi
          '';

          doCheck = true;

          passthru = {
            inherit rawBuildInputs rawNativeBuildInputs;
          };

          meta = {
            description = "Standalone C++ placement and timing optimization engine for ECC";
            mainProgram = "ecc-placeopt";
            platforms = pkgs.lib.platforms.linux;
          };
        });
      in {
        packages.default = mkEccPlaceopt {};

        devShells.default = pkgs.mkShell.override {
          stdenv = pkgs.ccacheStdenv;
        } {
          buildInputs = rawBuildInputs;
          nativeBuildInputs = rawNativeBuildInputs ++ (with pkgs; [ python3 gcc14 ]);
          shellHook = ''
            unset PYTHONPATH _PYTHON_SYSCONFIGDATA_NAME _PYTHON_HOST_PLATFORM
            export CCACHE_DIR="$PWD/.ccache"
            export CUDAHOSTCXX="${pkgs.gcc14}/bin/g++"
            export CUDAFLAGS="-isystem $PWD/cmake/cuda_glibc242_compat"
          '';
        };
      };
    };
}
