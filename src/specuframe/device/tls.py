"""TLS and framing for the Android direct protocol."""
import base64
import ssl
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

@contextmanager
def certificate(days=1, directory=None):
    with (tempfile.TemporaryDirectory() if directory is None else nullcontext(directory)) as tmp:
        key = Path(tmp) / "key.pem"
        cert = Path(tmp) / "cert.pem"
        if not key.exists() and not cert.exists():
            subprocess.run(
                [
                    "openssl",
                    "req",
                    "-x509",
                    "-newkey",
                    "ec",
                    "-pkeyopt",
                    "ec_paramgen_curve:prime256v1",
                    "-nodes",
                    "-days",
                    str(days),
                    "-subj",
                    "/CN=SpecuFrame",
                    "-keyout",
                    key,
                    "-out",
                    cert,
                ],
                check=True,
                capture_output=True,
            )
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(cert, key)
        der = ssl.PEM_cert_to_DER_cert(cert.read_text())
        yield ctx, base64.b64encode(der).decode("ascii")


def take(file, n):
    data = file.read(n)
    if len(data) != n:
        raise EOFError("Incomplete message")
    return data
