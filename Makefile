.PHONY: build release test test-release studio bench fuzz e2e fmt check clean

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

e2e:
	npx playwright test

fmt:
	cargo fmt --all

check:
	cargo check --workspace --all-targets

clean:
	cargo clean
