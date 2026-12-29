.PHONY: release-prep bench-compare verify fix lint format format-check type-check install develop test test-cov test-matrix test-matrix-cov pysentry docs docs-serve release-smoke

# Verify - check everything without making changes
verify: lint format-check type-check

# Fix - automatically fix what can be fixed
fix:
	uv run ruff check --fix .
	uv run ruff format .

# Individual targets
lint:
	uv run ruff check .

format-check:
	uv run ruff format --check .

format:
	uv run ruff format .

type-check:
	uv run ty check

# Install all dependencies
install:
	uv sync --all-groups

# Editable install of the Rust extension (run after clone or Rust/Python changes)
develop:
	bash scripts/develop.sh

# Before/after benchmark against the merge-base with main (run when opening a PR)
bench-compare:
	uv run python scripts/bench_compare.py

# Bump versions and the changelog from conventional commits (then open a normal PR)
release-prep:
	uv run python scripts/prepare_release.py

# Run tests
test:
	uv run pytest tests/ -v

# Run tests with coverage
test-cov:
	uv run pytest --cov --cov-report=xml --cov-report=term-missing

# Run tests across all Python versions
test-matrix:
	uv run --python 3.13 pytest tests/ -v

# Run tests with coverage across all Python versions
test-matrix-cov:
	uv run --python 3.13 pytest --cov --cov-report=xml --cov-report=term-missing


# Dependency vulnerability scanning
# GHSA-rr9w-vmjp-9cg9: Pillow ImageMath crash, no fixed release yet. Pillow is only
# pulled in by matplotlib (dev group). The scan fails again once a fix exists.
# PYSEC-2025-189, 192 to 197: reported against torch 2.6.0. The records give the last
# affected version as "2.6.0-NA" or "2.6.0-cu124" and no fixed version, so the scan
# flags every torch release. refloxide calls none of the affected functions.
pysentry:
	uv run pysentry-rs --ignore-while-no-fix GHSA-rr9w-vmjp-9cg9 \
		--ignore-while-no-fix PYSEC-2025-189 \
		--ignore-while-no-fix PYSEC-2025-192 \
		--ignore-while-no-fix PYSEC-2025-193 \
		--ignore-while-no-fix PYSEC-2025-194 \
		--ignore-while-no-fix PYSEC-2025-195 \
		--ignore-while-no-fix PYSEC-2025-196 \
		--ignore-while-no-fix PYSEC-2025-197


# Documentation
docs:
	uv run mkdocs build

docs-serve:
	uv run mkdocs serve

release-smoke:
	bash scripts/smoke_release.sh
