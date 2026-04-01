"""Module entry point for `python -m advanced_lunar_lander`.

Keeping the entry point thin makes it easier to discover the real command logic
inside `advanced_lunar_lander.cli`.
"""

from advanced_lunar_lander.cli import main


if __name__ == "__main__":
    main()
