const translations = {
    de: {
        start_ai_demo: "KI-Demo starten",
        reset_session: "Sitzung zurücksetzen",
        ai_only: "Nur KI",
        ai_vs_player: "KI vs. Spieler",
        player_only: "Nur Spieler",
        initializing_nn: "Initialisiere Neurales Netzwerk...",
        dqn_title: "Deep Q-Network",
        dqn_description: "Fortschrittlicher RL-Algorithmus mit Experience Replay und Target-Netzwerk-Stabilisierung",
        ai_score: "KI-Punkte",
        player_score: "Spieler-Punkte",
        time: "Zeit",
        episode: "Episode",
        action: "Aktion",
        simulation_speed: "Simulationsgeschwindigkeit",
        github_repository: "GitHub-Repository",
        readme_md: "README.md",
        header_badge: "Angetrieben durch ein neuronales Netzwerk",
        title_ai: "Flappy Bird KI",
        subtitle_ai: "Erleben Sie fortschrittliches Deep Reinforcement Learning in Aktion. Beobachten Sie, wie unser DQN-Agent mit übermenschlicher Präzision durch Hindernisse navigiert.",
        round_complete: "Runde abgeschlossen",
        ai_score_overlay: "KI-Punkte",
        player_score_overlay: "Spieler-Punkte",
        result_overlay: "Ergebnis",
        duration_overlay: "Dauer",
        restart_game_overlay: "Nochmal spielen",
        winner_ai: "Gewinner: KI",
        winner_player: "Gewinner: Spieler",
        draw: "Unentschieden"
    },
    en: {
        start_ai_demo: "Start AI Demo",
        reset_session: "Reset Session",
        ai_only: "AI Only",
        ai_vs_player: "AI vs Player",
        player_only: "Player Only",
        initializing_nn: "Initializing Neural Network...",
        dqn_title: "Deep Q-Network",
        dqn_description: "Advanced RL algorithm with experience replay and target network stabilization",
        ai_score: "AI Score",
        player_score: "Player Score",
        time: "Time",
        episode: "Episode",
        action: "Action",
        simulation_speed: "Simulation Speed",
        github_repository: "GitHub Repository",
        readme_md: "README.md",
        header_badge: "Neural Network Powered",
        title_ai: "Flappy Bird AI",
        subtitle_ai: "Experience advanced deep reinforcement learning in action. Watch as our DQN agent navigates through obstacles with superhuman precision.",
        round_complete: "Round Complete",
        ai_score_overlay: "AI Score",
        player_score_overlay: "Player Score",
        result_overlay: "Result",
        duration_overlay: "Duration",
        restart_game_overlay: "Play Again",
        winner_ai: "Winner: AI",
        winner_player: "Winner: Player",
        draw: "Draw"
    }
};

function getTranslation(key) {
    const lang = document.body.getAttribute('data-lang') || 'de';
    return translations[lang][key] || key;
}

function setLanguage(lang) {
    document.body.setAttribute('data-lang', lang);
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        const txt = (translations[lang] && translations[lang][key]) ? translations[lang][key] : key;
        // Preserve child elements (e.g., <span id="speedValue">) while updating only the text part
        const hasChildElements = Array.from(el.childNodes).some(n => n.nodeType === Node.ELEMENT_NODE);
        if (hasChildElements) {
            // Find or create a leading text node
            let textNode = Array.from(el.childNodes).find(n => n.nodeType === Node.TEXT_NODE);
            if (!textNode) {
                textNode = document.createTextNode('');
                el.insertBefore(textNode, el.firstChild);
            }
            // Ensure a space before preserved children
            textNode.nodeValue = txt + ' ';
        } else {
            el.textContent = txt;
        }
    });

    // Update modal language toggle
    const modal = document.getElementById('readmeModal');
    if (modal) {
        modal.setAttribute('data-lang', lang);
        const btnDE = document.getElementById('btnDE');
        const btnEN = document.getElementById('btnEN');
        if (btnDE && btnEN) {
            btnDE.classList.toggle('active', lang === 'de');
            btnEN.classList.toggle('active', lang === 'en');
            btnDE.setAttribute('aria-pressed', String(lang === 'de'));
            btnEN.setAttribute('aria-pressed', String(lang === 'en'));
        }
    }

    // Update main language toggle
    const btnMainDE = document.getElementById('btnMainDE');
    const btnMainEN = document.getElementById('btnMainEN');
    if (btnMainDE && btnMainEN) {
        btnMainDE.classList.toggle('active', lang === 'de');
        btnMainEN.classList.toggle('active', lang === 'en');
        btnMainDE.setAttribute('aria-pressed', String(lang === 'de'));
        btnMainEN.setAttribute('aria-pressed', String(lang === 'en'));
    }
}

function setupLanguageToggle() {
    // Modal toggle
    const btnDE = document.getElementById('btnDE');
    const btnEN = document.getElementById('btnEN');
    if (btnDE && btnEN) {
        btnDE.addEventListener('click', () => setLanguage('de'));
        btnEN.addEventListener('click', () => setLanguage('en'));
    }

    // Main toggle
    const btnMainDE = document.getElementById('btnMainDE');
    const btnMainEN = document.getElementById('btnMainEN');
    if (btnMainDE && btnMainEN) {
        btnMainDE.addEventListener('click', () => setLanguage('de'));
        btnMainEN.addEventListener('click', () => setLanguage('en'));
    }
}

document.addEventListener('DOMContentLoaded', () => {
    setupLanguageToggle();
    setLanguage('de'); // Set default language
});