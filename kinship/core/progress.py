"""User-facing progress messages. Warnings use ``warnings.warn``."""


def progress(message: str, *, verbose: bool = True) -> None:
    if verbose:
        print(message)
