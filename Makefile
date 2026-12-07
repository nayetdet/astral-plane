.PHONY: run view lint format typecheck

run:
	PYTHONUNBUFFERED=1 uv run python -m astral_plane

view:
	@test -n "$(word 2,$(MAKECMDGOALS))" || { echo "Uso: make view arquivo.ply"; exit 1; }
	uv run python scripts/view_point_cloud.py "$(word 2,$(MAKECMDGOALS))"

ifeq ($(firstword $(MAKECMDGOALS)),view)
%:
	@:
endif

lint:
	ruff check .

format:
	ruff format .

typecheck:
	uv run mypy src
