"""Compatibility entry for converting a dry vocal with adaptive breath control."""
from dry_vocal import convert as convert_voice, main


def convert(guide, shift=7):
    return convert_voice("adaptive", guide, shift)


if __name__ == "__main__":
    main()
