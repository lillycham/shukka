{
  # The smoke tests run run.sh through a stub `nix`; with SHUKKA_E2E_REAL_NIX=1
  # (or on a real instance) this flake is evaluated for real.
  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  outputs = { self, nixpkgs }:
    let forAll = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" "aarch64-darwin" "x86_64-darwin" ];
    in {
      apps = forAll (system: {
        default = {
          type = "app";
          program = toString (nixpkgs.legacyPackages.${system}.writeShellScript "shukka-test-app"
            (builtins.readFile ./run.sh));
        };
      });
    };
}
