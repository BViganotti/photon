.PHONY: build release test test-release studio bench fuzz goldens e2e fmt check clean

build:
	cargo build --workspace

release:
	cargo build --release --workspace

test:
	cargo test --workspace

test-release:
	cargo test --release --workspace

studio:
	cargo run --release -p photon-studio

bench:
	cargo run --release -p photon-tools -- bench

fuzz:
	cargo run --release -p photon-tools -- fuzz

goldens:
	cargo run --release -p photon-tools -- goldens --check

e2e:
	cd tests/browser && npm install --no-audit --no-fund
	cd tests/browser && node studio.test.mjs

fmt:
	cargo fmt --all

check:
	cargo check --workspace --all-targets

clean:
	cargo clean
