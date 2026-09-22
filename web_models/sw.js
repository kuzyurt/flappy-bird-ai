// Service Worker for Flappy Bird AI PWA
const CACHE_NAME = 'flappy-bird-ai-v1.0.0';
const STATIC_CACHE = 'flappy-bird-static-v1';
const DYNAMIC_CACHE = 'flappy-bird-dynamic-v1';

// Files to cache for offline functionality
const STATIC_FILES = [
    './flappy_bird_mobile.html',
    './app.js',
    './i18n.js',
    './manifest.json',
    './models/flappy_bird_dqn.onnx',
    // Add Google Fonts
    'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap',
    'https://fonts.gstatic.com/s/inter/v12/UcCO3FwrK3iLTeHuS_fvQtMwCp50KnMw2boKoduKmMEVuLyfAZ9hiA.woff2'
];

// Network-first resources (always try network first)
const NETWORK_FIRST = [
    './models/',
    'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort.min.js'
];

// Cache-first resources (try cache first, fallback to network)
const CACHE_FIRST = [
    'https://fonts.googleapis.com/',
    'https://fonts.gstatic.com/'
];

// Install event - cache static resources
self.addEventListener('install', (event) => {
    console.log('[SW] Installing service worker...');
    
    event.waitUntil(
        caches.open(STATIC_CACHE)
            .then((cache) => {
                console.log('[SW] Caching static files');
                return cache.addAll(STATIC_FILES.filter(url => !url.includes('models/')));
            })
            .then(() => {
                console.log('[SW] Static files cached successfully');
                return self.skipWaiting();
            })
            .catch((error) => {
                console.error('[SW] Failed to cache static files:', error);
            })
    );
});

// Activate event - clean up old caches
self.addEventListener('activate', (event) => {
    console.log('[SW] Activating service worker...');
    
    event.waitUntil(
        caches.keys()
            .then((cacheNames) => {
                return Promise.all(
                    cacheNames.map((cacheName) => {
                        if (cacheName !== STATIC_CACHE && cacheName !== DYNAMIC_CACHE) {
                            console.log('[SW] Deleting old cache:', cacheName);
                            return caches.delete(cacheName);
                        }
                    })
                );
            })
            .then(() => {
                console.log('[SW] Service worker activated');
                return self.clients.claim();
            })
    );
});

// Fetch event - handle network requests with different strategies
self.addEventListener('fetch', (event) => {
    const { request } = event;
    const url = new URL(request.url);
    
    // Skip non-GET requests
    if (request.method !== 'GET') {
        return;
    }
    
    // Skip chrome-extension and other non-http(s) requests
    if (!url.protocol.startsWith('http')) {
        return;
    }
    
    event.respondWith(handleFetch(request));
});

async function handleFetch(request) {
    const url = new URL(request.url);
    
    try {
        // Network-first strategy for critical resources
        if (NETWORK_FIRST.some(pattern => url.href.includes(pattern))) {
            return await networkFirst(request);
        }
        
        // Cache-first strategy for fonts and static assets
        if (CACHE_FIRST.some(pattern => url.href.includes(pattern))) {
            return await cacheFirst(request);
        }
        
        // Stale-while-revalidate for HTML and JS files
        if (url.pathname.endsWith('.html') || url.pathname.endsWith('.js')) {
            return await staleWhileRevalidate(request);
        }
        
        // Default: Cache-first with network fallback
        return await cacheFirst(request);
        
    } catch (error) {
        console.error('[SW] Fetch failed:', error);
        
        // Return offline fallback for HTML requests
        if (request.headers.get('accept')?.includes('text/html')) {
            return await getOfflineFallback();
        }
        
        throw error;
    }
}

// Network-first strategy
async function networkFirst(request) {
    try {
        const networkResponse = await fetch(request);
        
        if (networkResponse.ok) {
            const cache = await caches.open(DYNAMIC_CACHE);
            cache.put(request, networkResponse.clone());
        }
        
        return networkResponse;
    } catch (error) {
        console.log('[SW] Network failed, trying cache:', request.url);
        const cachedResponse = await caches.match(request);
        
        if (cachedResponse) {
            return cachedResponse;
        }
        
        throw error;
    }
}

// Cache-first strategy
async function cacheFirst(request) {
    const cachedResponse = await caches.match(request);
    
    if (cachedResponse) {
        return cachedResponse;
    }
    
    try {
        const networkResponse = await fetch(request);
        
        if (networkResponse.ok) {
            const cache = await caches.open(DYNAMIC_CACHE);
            cache.put(request, networkResponse.clone());
        }
        
        return networkResponse;
    } catch (error) {
        console.error('[SW] Cache-first failed:', error);
        throw error;
    }
}

// Stale-while-revalidate strategy
async function staleWhileRevalidate(request) {
    const cachedResponse = await caches.match(request);
    
    const fetchPromise = fetch(request).then((networkResponse) => {
        if (networkResponse.ok) {
            const cache = caches.open(DYNAMIC_CACHE);
            cache.then(c => c.put(request, networkResponse.clone()));
        }
        return networkResponse;
    }).catch(() => {
        // Network failed, but we might have cache
        return cachedResponse;
    });
    
    return cachedResponse || await fetchPromise;
}

// Offline fallback
async function getOfflineFallback() {
    const cache = await caches.open(STATIC_CACHE);
    return await cache.match('./flappy_bird_mobile.html') || new Response(
        `<!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Offline - Flappy Bird AI</title>
            <style>
                body { 
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    background: #0a0a0a; 
                    color: white; 
                    text-align: center; 
                    padding: 50px 20px;
                    margin: 0;
                }
                .offline-container {
                    max-width: 400px;
                    margin: 0 auto;
                }
                .offline-icon {
                    font-size: 4rem;
                    margin-bottom: 1rem;
                }
                h1 { color: #3b82f6; margin-bottom: 1rem; }
                p { margin-bottom: 2rem; opacity: 0.8; }
                button {
                    background: #3b82f6;
                    color: white;
                    border: none;
                    padding: 12px 24px;
                    border-radius: 8px;
                    font-size: 1rem;
                    cursor: pointer;
                }
                button:hover { background: #2563eb; }
            </style>
        </head>
        <body>
            <div class="offline-container">
                <div class="offline-icon">🐦</div>
                <h1>You're Offline</h1>
                <p>The Flappy Bird AI app is not available right now. Please check your internet connection and try again.</p>
                <button onclick="window.location.reload()">Try Again</button>
            </div>
        </body>
        </html>`,
        {
            headers: { 'Content-Type': 'text/html' }
        }
    );
}

// Background sync for when connection is restored
self.addEventListener('sync', (event) => {
    console.log('[SW] Background sync triggered:', event.tag);
    
    if (event.tag === 'background-sync') {
        event.waitUntil(doBackgroundSync());
    }
});

async function doBackgroundSync() {
    try {
        // Preload critical resources when connection is restored
        const cache = await caches.open(DYNAMIC_CACHE);
        const criticalResources = [
            './models/flappy_bird_dqn.onnx',
            'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort.min.js'
        ];
        
        await Promise.all(
            criticalResources.map(async (url) => {
                try {
                    const response = await fetch(url);
                    if (response.ok) {
                        await cache.put(url, response);
                        console.log('[SW] Preloaded:', url);
                    }
                } catch (error) {
                    console.log('[SW] Failed to preload:', url, error);
                }
            })
        );
    } catch (error) {
        console.error('[SW] Background sync failed:', error);
    }
}

// Push notifications (for future features)
self.addEventListener('push', (event) => {
    if (!event.data) return;
    
    const data = event.data.json();
    const options = {
        body: data.body,
        icon: './manifest-icon-192.png',
        badge: './manifest-icon-192.png',
        vibrate: [100, 50, 100],
        data: data.data,
        actions: [
            {
                action: 'open',
                title: 'Open App',
                icon: './manifest-icon-192.png'
            },
            {
                action: 'close',
                title: 'Close',
                icon: './manifest-icon-192.png'
            }
        ]
    };
    
    event.waitUntil(
        self.registration.showNotification(data.title, options)
    );
});

// Notification click handling
self.addEventListener('notificationclick', (event) => {
    event.notification.close();
    
    if (event.action === 'open') {
        event.waitUntil(
            clients.openWindow('./flappy_bird_mobile.html')
        );
    }
});

// Message handling for communication with main thread
self.addEventListener('message', (event) => {
    const { type, payload } = event.data;
    
    switch (type) {
        case 'SKIP_WAITING':
            self.skipWaiting();
            break;
        case 'GET_VERSION':
            event.ports[0].postMessage({ version: CACHE_NAME });
            break;
        case 'CLEAR_CACHE':
            clearAllCaches().then(() => {
                event.ports[0].postMessage({ success: true });
            });
            break;
    }
});

async function clearAllCaches() {
    const cacheNames = await caches.keys();
    await Promise.all(cacheNames.map(name => caches.delete(name)));
    console.log('[SW] All caches cleared');
}