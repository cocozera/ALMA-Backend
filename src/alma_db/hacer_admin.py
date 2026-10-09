# Uso en el servidor, nunca desde la app: python -m alma_db.hacer_admin <email> [--quitar]

from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

from alma_db.database import SessionLocal
from alma_db.models import Usuario


def asignar_rol(email: str, admin: bool = True) -> bool:
    with SessionLocal() as db:
        usuario = db.scalar(select(Usuario).where(Usuario.email == email.strip().lower()))
        if usuario is None:
            return False
        usuario.rol = "admin" if admin else "usuario"
        db.commit()
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Da o quita el rol de admin a una cuenta.")
    parser.add_argument("email")
    parser.add_argument("--quitar", action="store_true", help="vuelve la cuenta a rol usuario")
    args = parser.parse_args(argv)

    if not asignar_rol(args.email, admin=not args.quitar):
        print(f"No existe una cuenta con el email {args.email}.", file=sys.stderr)
        return 1
    print(f"{args.email}: rol {'usuario' if args.quitar else 'admin'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
