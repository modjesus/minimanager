/* MiniManager service worker.
   Two jobs: make the app open with no signal, and make a new release actually
   reach the phone.

   CACHE must change on every release. If it does not, browsers keep serving
   the old index.html and the release is invisible. */
const CACHE = 'minimanager-v104';
/* v089: the tools for your own miniature (47 MB) stay put from one release to the next.
   Change this name only when the big files in own/ change. The small ones (engine.js, base.js)
   carry a number after their name instead. */
const OWN = 'mm-own-1';
/* the front page and the app. Both open with no signal */
const SHELL = ['/', '/app/'];

self.addEventListener('install', e => {
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    /* cache:'reload' matters: without it the worker can fetch the shell through
       the browser's own HTTP cache and store the very copy it meant to replace. */
    await Promise.all(SHELL.map(u => c.add(new Request(u, { cache:'reload' }))));
    self.skipWaiting();
  })());
});

self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k !== CACHE && k !== OWN).map(k => caches.delete(k)));
    /* v096: replaced by see-1.bin and see-2.bin */ (await caches.open(OWN)).delete('/own/cut.bin.gz');
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  if (req.mode === 'navigate'){
    /* v086: only the app's own address. A mistyped one is not the app, and used to
       replace the stored copy with a "not found" page. */
    const page = { '/':'/', '/index.html':'/', '/app/':'/app/', '/app':'/app/', '/app/index.html':'/app/' }[url.pathname];
    if (!page) return;
    e.respondWith((async () => {
      const cached = await caches.match(page);
      const net = (async () => {
        /* v095: past the browser's own ten minute memory, which could put an old page back in the stored copy */
        const fresh = await fetch(new Request(req, { cache:'no-cache' }));
        /* a server error or a hotel sign-in page is never kept as the app */
        if (!fresh.ok || fresh.redirected) return cached || fresh;
        const c = await caches.open(CACHE);
        await c.put(page, fresh.clone());
        return fresh;
      })();
      try {
        if (!cached) return await net;
        /* three seconds, then the stored copy; a late answer is kept for next time */
        e.waitUntil(net.catch(() => {}));
        return await Promise.race([net, new Promise(ok => setTimeout(() => ok(cached), 3000))]);
      } catch (err){
        if (cached) return cached;
        return new Response(
          '<!doctype html><meta charset=utf-8><title>Offline</title>' +
          '<body style="font-family:system-ui;padding:40px;text-align:center">' +
          '<h1>MiniManager is offline</h1>' +
          '<p>No stored copy was found on this device yet. Open it once with a connection.</p>',
          { headers:{ 'content-type':'text/html; charset=utf-8' }, status:503 });
      }
    })());
    return;
  }

  e.respondWith((async () => {
    const hit = await caches.match(req);
    if (hit) return hit;
    const res = await fetch(req);
    if (res && res.ok && res.type === 'basic'){
      const c = await caches.open(/^\/(own|pen|dep|hon)\//.test(url.pathname) ? OWN : CACHE);
      c.put(req, res.clone()).catch(() => {});
    }
    return res;
  })());
});
