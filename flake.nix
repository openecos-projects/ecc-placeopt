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
          curl
          eigen
          flex
          gflags
          glog
          gmp
          hwloc
          libunwind
          metis
          qhull
          spdlog
          tbb_2022
          tcl
          zlib
        ];
        rawNativeBuildInputs = with pkgs; [
          binutils
          bison
          cmake
          flex
          glibc.bin
          ninja
          patchelf
          pkg-config
          swig
          tcl
        ];
        defaultCuddPkg = pkgs.stdenv.mkDerivation {
          pname = "cudd";
          version = "3.0.0";
          src = pkgs.fetchFromGitHub {
            owner = "The-OpenROAD-Project";
            repo = "cudd";
            tag = "3.0.0";
            hash = "sha256-ybsFPcggPsb6lfZbWbwxNTuZSOC7lLNY/iZSTvyFmdU=";
          };
          dontDisableStatic = true;
          env.CFLAGS = "-O2 -fPIC";
          enableParallelBuilding = true;
        };
        defaultAbcSource = pkgs.fetchFromGitHub {
          owner = "berkeley-abc";
          repo = "abc";
          rev = "d527cfab4ad731b767ea0a2be2021d920d3afece";
          hash = "sha256-LKB+O64nXPN3sR76JzQ6oO8IS5M4AnNdgCSCLe0o7rw=";
        };

        mkEccPlaceopt = pkgs.lib.makeOverridable ({
          eccToolsPlaceoptDir ? null,
          eccToolsSourceDir ? null,
          enableOpenSta ? false,
          placeoptCommit ? (self.rev or self.dirtyRev or "nix"),
          eccToolsCommit ? null,
          abcSource ? defaultAbcSource,
          cuddPkg ? defaultCuddPkg,
          torchPkg ? pkgs.python3Packages.torch,
          enableCuda ? false,
          cudaArchitectures ? "89",
        }: pkgs.stdenv.mkDerivation {
          pname = "ecc-placeopt";
          version = "0.2.0-${builtins.substring 0 7 placeoptCommit}";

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

          buildInputs = rawBuildInputs ++ [ torchPkg torchPkg.dev ]
            ++ pkgs.lib.optionals (enableOpenSta && cuddPkg != null) [ cuddPkg ];
          nativeBuildInputs = rawNativeBuildInputs;

          cmakeFlags = [
            "-DCMAKE_BUILD_TYPE=Release"
            "-DCMAKE_INSTALL_BINDIR=bin"
            "-DCMAKE_INSTALL_LIBDIR=lib"
            "-DCMAKE_INSTALL_LIBEXECDIR=libexec"
            "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON"
            "-DECC_PLACEOPT_GIT_COMMIT=${placeoptCommit}"
            "-DECC_PLACEOPT_ENABLE_CUDA=${if enableCuda then "ON" else "OFF"}"
            "-DTorch_DIR=${torchPkg.dev}/share/cmake/Torch"
          ] ++ pkgs.lib.optionals (eccToolsCommit != null) [
            "-DECC_PLACEOPT_ECCTOOLS_GIT_COMMIT=${eccToolsCommit}"
          ] ++ pkgs.lib.optionals enableCuda [
            "-DCMAKE_CUDA_ARCHITECTURES=${cudaArchitectures}"
          ] ++ pkgs.lib.optionals (eccToolsPlaceoptDir != null) [
            "-DEccToolsPlaceopt_DIR=${eccToolsPlaceoptDir}"
          ] ++ pkgs.lib.optionals (eccToolsSourceDir != null) [
            "-DBUILD_TESTING=OFF"
            "-DBUILD_STATIC_LIB=OFF"
            "-DBUILD_EXTRA_UNIT_TESTS=OFF"
            "-DUSE_TCL_READLINE=OFF"
            "-DIECO_ENABLE_OPENSTA=${if enableOpenSta then "ON" else "OFF"}"
          ] ++ pkgs.lib.optionals (abcSource != null) [
            "-DECC_PLACEOPT_ABC_SOURCE_DIR=${abcSource}"
          ] ++ pkgs.lib.optionals (enableOpenSta && eccToolsSourceDir != null && cuddPkg != null) [
            "-DCUDD_DIR=${cuddPkg}"
          ];

          preConfigure =
            if eccToolsSourceDir != null then ''
              # ecc-tools' flute3 MakeDatVar.tcl writes temporary .b64 files beside its
              # source .dat files and sets RUNTIME_OUTPUT_DIRECTORY under PROJECT_SOURCE_DIR/bin.
              # Stage a writable copy inside $TMPDIR so Nix store inputs remain immutable.
              rm -rf "$TMPDIR/ecc-tools-src"
              cp -r "${eccToolsSourceDir}" "$TMPDIR/ecc-tools-src"
              chmod -R u+w "$TMPDIR/ecc-tools-src"
              cmakeFlagsArray+=("-DECC_TOOLS_SOURCE_DIR=$TMPDIR/ecc-tools-src")
            ''
            else pkgs.lib.optionalString (eccToolsPlaceoptDir == null) ''
              if [ -z "''${EccToolsPlaceopt_DIR:-}" ] && [ -z "''${ECC_TOOLS_SOURCE_DIR:-}" ]; then
                echo "error: pass eccToolsPlaceoptDir or eccToolsSourceDir via .override { ... }" >&2
                exit 1
              fi
            '';

          doCheck = true;

          postFixup = ''
            # Nix fixupPhase strips symbols and shrinks RPATHs after cmake --install,
            # so refresh elf_sha256 in build-manifest.json to match the final binary.
            manifest="$out/share/ecc-placeopt/build-manifest.json"
            if [ -f "$manifest" ] && [ -f "$out/bin/ecc-placeopt" ]; then
              final_sha="$(sha256sum "$out/bin/ecc-placeopt" | awk '{print $1}')"
              sed -i -E "s/\"elf_sha256\": \"[0-9a-f]+\"/\"elf_sha256\": \"$final_sha\"/" "$manifest"
            fi
          '';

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
