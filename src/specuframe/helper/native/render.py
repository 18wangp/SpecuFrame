"""DSH's unchanged Turndown/GFM and output renderers, embedded in Python."""

import json
import threading
from pathlib import Path
import quickjs
from ada_url import URL


class DshRenderer:
    def __init__(self):
        self._lock = threading.Lock()
        self._ctx = quickjs.Context()
        self._ctx.set_memory_limit(256 * 1024 * 1024)
        self._ctx.set_max_stack_size(8 * 1024 * 1024)

        # QuickJS has no browser URL global. Ada implements the same WHATWG
        # URL standard used by Node; do not replace parsing with string splits.
        def hostname(value):
            try:
                return json.dumps({"hostname": URL(value).hostname})
            except ValueError:
                return json.dumps({"error": True})

        self._ctx.add_callable("_dsh_url_hostname", hostname)
        self._ctx.eval("""
          globalThis.URL=class URL {
            constructor(value) {
              const parsed=JSON.parse(_dsh_url_hostname(String(value)));
              if(parsed.error)throw new TypeError('Invalid URL');
              this.hostname=parsed.hostname;
            }
          };
        """)
        self._ctx.eval("""
          var console={log(){},warn(){},error(){}};
          function setTimeout(){throw Error("Timer invoked by synchronous HTML converter");}
          var clearTimeout=setTimeout,setInterval=setTimeout,clearInterval=setTimeout;
          if(!Array.prototype.at)Object.defineProperty(Array.prototype,'at',{value:function(n){n=Math.trunc(n)||0;if(n<0)n+=this.length;return this[n];}});
        """)
        self._ctx.eval((Path(__file__).parent / "vendor/web_render.js").read_text())
        self._fetch = self._ctx.get("dshFetch")
        self._search = self._ctx.get("dshSearch")

    def fetch(self, result, maximum=200000):
        with self._lock:
            return self._fetch(
                json.dumps(dict(result=result, max=maximum), ensure_ascii=False)
            )

    def search(self, result):
        with self._lock:
            return self._search(json.dumps(result, ensure_ascii=False))
