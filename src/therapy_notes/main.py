def main() -> None:
    """Launch the client app (therapist's machine)."""
    from .client.ui.app import run

    run()


if __name__ == "__main__":
    main()
