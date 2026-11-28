// Service Worker for Flappy Bird AI PWA
const CACHE_NAME = 'flappy-bird-ai-v1.1.0';
const STATIC_CACHE = 'flappy-bird-static-v2';
const DYNAMIC_CACHE = 'flappy-bird-dynamic-v2';

// Local files required for offline functionality
const STATIC_FILES = [
    './game_demo.html',
    './flappy_bird_mobile.html',
    './app.js',
    './i18n.js',
    './manifest.json',
    './flappy_bird_dqn.onnx',
    './flappybird.png',
    './flappybirdblue2.png'
];

const NETWORK_FIRST = [
    './flappy_bird_dqn.onnx',
    'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/'
];

const CACHE_FIRST = [
    'https://fonts.googleapis.com/',
    'https://fonts.gstatic.com/'
];

self.addEventListener('install', (event) => {
    event.waitUntil(
        caches.open(STATIC_CACHE)
            .then((cache) => cache.addAll(STATIC_FILES))
            .then(() => self.skipWaiting())
            .catch((error) => {
                console.error('[SW] Failed to cache static files:', error);
            })
    );
});

self.addEventListener('activate', (event) => {
    event.waitUntil(
        caches.keys()
            .then((cacheNames) => Promise.all(
                cacheNames.map((cacheName) => {
                    if (cacheName !== STATIC_CACHE && cacheName !== DYNAMIC_CACHE) {
                        return caches.delete(cacheName);
                    }
                })
            ))
            .then(() => self.clients.claim())
    );
});

self.addEventListener('fetch', (event) => {
    const { request } = event;
    const url = new URL(request.url);
    if (request.method !== 'GET' || !url.protocol.startsWith('http')) {
        return;
    }
    event.respondWith(handleFetch(request));
});

async function handleFetch(request) {
    const url = new URL(request.url);
    try {
        if (NETWORK_FIRST.some((pattern) => url.href.includes(pattern))) {
            return await networkFirst(request);
        }
        if (CACHE_FIRST.some((pattern) => url.href.includes(pattern))) {
            return await cacheFirst(request);
        }
        if (url.pathname.endsWith('.html') || url.pathname.endsWith('.js')) {
            return await staleWhileRevalidate(request);
        }
        return await cacheFirst(request);
    } catch (error) {
        if (request.headers.get('accept')?.includes('text/html')) {
            return await getOfflineFallback();
        }
        throw error;
    }
}

async function networkFirst(request) {
    try {
        const networkResponse = await fetch(request);
        if (networkResponse.ok) {
            const cache = await caches.open(DYNAMIC_CACHE);
            cache.put(request, networkResponse.clone());
        }
        return networkResponse;
    } catch (error) {
        const cachedResponse = await caches.match(request);
        if (cachedResponse) {
            return cachedResponse;
        }
        throw error;
    }
}

async function cacheFirst(request) {
    const cachedResponse = await caches.match(request);
    if (cachedResponse) {
        return cachedResponse;
    }
    const networkResponse = await fetch(request);
    if (networkResponse.ok) {
        const cache = await caches.open(DYNAMIC_CACHE);
        cache.put(request, networkResponse.clone());
    }
    return networkResponse;
}

async function staleWhileRevalidate(request) {
    const cachedResponse = await caches.match(request);
    const fetchPromise = fetch(request).then((networkResponse) => {
        if (networkResponse.ok) {
            caches.open(DYNAMIC_CACHE).then((c) => c.put(request, networkResponse.clone()));
        }
        return networkResponse;
    }).catch(() => cachedResponse);
    return cachedResponse || await fetchPromise;
}

async function getOfflineFallback() {
    const cache = await caches.open(STATIC_CACHE);
    return (await cache.match('./flappy_bird_mobile.html')) ||
        (await cache.match('./game_demo.html')) ||
        new Response(
            `<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Offline - Flappy Bird AI</title></head><body style="font-family:sans-serif;background:#0f172a;color:#fff;text-align:center;padding:48px 20px;"><h1>You're Offline</h1><p>Check your connection and reload to retry.</p><button onclick="window.location.reload()">Try Again</button></body></html>`,
            { headers: { 'Content-Type': 'text/html' } }
        );
}

self.addEventListener('sync', (event) => {
    if (event.tag === 'background-sync') {
        event.waitUntil(doBackgroundSync());
    }
});

async function doBackgroundSync() {
    const cache = await caches.open(DYNAMIC_CACHE);
    const criticalResources = [
        './flappy_bird_dqn.onnx',
        'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort.min.js'
    ];
    await Promise.all(
        criticalResources.map(async (url) => {
            try {
                const response = await fetch(url);
                if (response.ok) {
                    await cache.put(url, response);
                }
            } catch (_) {
                // ignore offline sync failures
            }
        })
    );
}

self.addEventListener('push', (event) => {
    if (!event.data) return;
    const data = event.data.json();
    event.waitUntil(
        self.registration.showNotification(data.title || 'Flappy Bird AI', {
            body: data.body || '',
            vibrate: [100, 50, 100],
            data: data.data
        })
    );
});

self.addEventListener('notificationclick', (event) => {
    event.notification.close();
    event.waitUntil(clients.openWindow('./flappy_bird_mobile.html'));
});

self.addEventListener('message', (event) => {
    const { type } = event.data || {};
    if (type === 'SKIP_WAITING') {
        self.skipWaiting();
    } else if (type === 'GET_VERSION' && event.ports[0]) {
        event.ports[0].postMessage({ version: CACHE_NAME });
    } else if (type === 'CLEAR_CACHE') {
        caches.keys()
            .then((names) => Promise.all(names.map((n) => caches.delete(n))))
            .then(() => {
                if (event.ports[0]) event.ports[0].postMessage({ success: true });
            });
    }
});
