{
  description = "shukka: run Nix flake apps on rented Vast.ai GPUs";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAll = f: nixpkgs.lib.genAttrs systems (s: f nixpkgs.legacyPackages.${s});
    in {
      packages = forAll (pkgs: rec {
        shukka = pkgs.python3Packages.buildPythonApplication {
          pname = "shukka";
          version = "0.1.0";
          meta.license = pkgs.lib.licenses.mit;
          pyproject = true;
          src = ./.;
          build-system = [ pkgs.python3Packages.setuptools ];
          makeWrapperArgs = [ "--prefix" "PATH" ":" (pkgs.lib.makeBinPath [ pkgs.vastai pkgs.openssh pkgs.gnutar pkgs.gzip ]) ];
          nativeCheckInputs = [ pkgs.bash pkgs.gnutar pkgs.gzip pkgs.coreutils ];
          checkPhase = ''
            runHook preCheck
            python -m unittest discover -s tests -v
            runHook postCheck
          '';
        };
        default = shukka;
      });

      apps = forAll (pkgs: {
        default = { type = "app"; program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.shukka}/bin/shukka"; };
      });

      devShells = forAll (pkgs: {
        default = pkgs.mkShell {
          packages = [ pkgs.python3 pkgs.vastai pkgs.openssh pkgs.shellcheck ];
        };
      });
    };
}
