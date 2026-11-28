const translations = {
    de: {
        start_ai_demo: "KI-Demo starten",
        reset_session: "Zurücksetzen",
        ai_only: "Nur KI",
        ai_vs_player: "KI vs. Spieler",
        player_only: "Nur Spieler",
        initializing_nn: "Initialisiere Neurales Netzwerk...",
        model_loading: "Lade KI-Modell...",
        model_ready: "KI-Modell bereit!",
        model_failed: "KI-Modell konnte nicht geladen werden",
        dqn_title: "Deep Q-Network",
        dqn_description: "RL-Algorithmus mit Experience Replay und Target-Netzwerk-Stabilisierung",
        ai_score: "KI-Punkte",
        player_score: "Spieler-Punkte",
        time: "Zeit",
        episode: "Episode",
        action: "Aktion",
        action_jump: "Sprung",
        action_wait: "Warten",
        action_waiting_model: "Warte",
        simulation_speed: "Simulationsgeschwindigkeit",
        github_repository: "GitHub-Repository",
        readme_md: "README.md",
        header_badge: "Angetrieben durch ein neuronales Netzwerk",
        title_ai: "Flappy Bird KI",
        subtitle_ai: "Beobachten Sie den trainierten DQN-Agenten live im Browser oder treten Sie direkt gegen ihn an.",
        round_complete: "Runde abgeschlossen",
        score_overlay: "Punkte",
        ai_score_overlay: "KI-Punkte",
        player_score_overlay: "Spieler-Punkte",
        result_overlay: "Ergebnis",
        duration_overlay: "Dauer",
        restart_game_overlay: "Nochmal spielen",
        winner_ai: "Gewinner: KI",
        winner_player: "Gewinner: Spieler",
        draw: "Unentschieden",
        start_ai_only: "▶ Nur KI starten",
        start_ai_duel: "▶ KI-Duell starten",
        start_solo: "▶ Solo starten",
        pause_ai_only: "⏸ Pause (Nur KI)",
        pause_ai_duel: "⏸ Pause (KI-Duell)",
        pause_solo: "⏸ Pause (Solo)",
        resume_ai_only: "▶ Fortsetzen (Nur KI)",
        resume_ai_duel: "▶ Fortsetzen (KI-Duell)",
        resume_solo: "▶ Fortsetzen (Solo)",
        restart_round: "🔄 Nochmal spielen"
    },
    en: {
        start_ai_demo: "Start AI Demo",
        reset_session: "Reset Session",
        ai_only: "AI Only",
        ai_vs_player: "AI vs Player",
        player_only: "Player Only",
        initializing_nn: "Initializing Neural Network...",
        model_loading: "Loading AI model...",
        model_ready: "AI model ready!",
        model_failed: "Failed to load AI model",
        dqn_title: "Deep Q-Network",
        dqn_description: "RL algorithm with experience replay and target network stabilization",
        ai_score: "AI Score",
        player_score: "Player Score",
        time: "Time",
        episode: "Episode",
        action: "Action",
        action_jump: "Jump",
        action_wait: "Wait",
        action_waiting_model: "Waiting",
        simulation_speed: "Simulation Speed",
        github_repository: "GitHub Repository",
        readme_md: "README.md",
        header_badge: "Neural Network Powered",
        title_ai: "Flappy Bird AI",
        subtitle_ai: "Watch the trained DQN agent navigate obstacles live in the browser or challenge it head-to-head.",
        round_complete: "Round Complete",
        score_overlay: "Score",
        ai_score_overlay: "AI Score",
        player_score_overlay: "Player Score",
        result_overlay: "Result",
        duration_overlay: "Duration",
        restart_game_overlay: "Play Again",
        winner_ai: "Winner: AI",
        winner_player: "Winner: Player",
        draw: "Draw",
        start_ai_only: "▶ Start AI Only",
        start_ai_duel: "▶ Start AI Duel",
        start_solo: "▶ Start Solo",
        pause_ai_only: "⏸ Pause (AI Only)",
        pause_ai_duel: "⏸ Pause (AI Duel)",
        pause_solo: "⏸ Pause (Solo)",
        resume_ai_only: "▶ Resume (AI Only)",
        resume_ai_duel: "▶ Resume (AI Duel)",
        resume_solo: "▶ Resume (Solo)",
        restart_round: "🔄 Start Again"
    }
};

function getTranslation(key) {
    const lang = document.body.getAttribute('data-lang') || 'en';
    return (translations[lang] && translations[lang][key]) || translations.en[key] || key;
}

function setLanguage(lang) {
    if (!translations[lang]) lang = 'en';
    document.body.setAttribute('data-lang', lang);
    document.documentElement.lang = lang;

    document.querySelectorAll('[data-i18n]').forEach((el) => {
        const key = el.getAttribute('data-i18n');
        const txt = getTranslation(key);
        const hasChildElements = Array.from(el.childNodes).some((n) => n.nodeType === Node.ELEMENT_NODE);
        if (hasChildElements) {
            let textNode = Array.from(el.childNodes).find((n) => n.nodeType === Node.TEXT_NODE);
            if (!textNode) {
                textNode = document.createTextNode('');
                el.insertBefore(textNode, el.firstChild);
            }
            textNode.nodeValue = txt + ' ';
        } else {
            el.textContent = txt;
        }
    });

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

    const btnMainDE = document.getElementById('btnMainDE');
    const btnMainEN = document.getElementById('btnMainEN');
    if (btnMainDE && btnMainEN) {
        btnMainDE.classList.toggle('active', lang === 'de');
        btnMainEN.classList.toggle('active', lang === 'en');
        btnMainDE.setAttribute('aria-pressed', String(lang === 'de'));
        btnMainEN.setAttribute('aria-pressed', String(lang === 'en'));
    }

    if (typeof window.onLanguageChanged === 'function') {
        window.onLanguageChanged(lang);
    }
}

function setupLanguageToggle() {
    const btnDE = document.getElementById('btnDE');
    const btnEN = document.getElementById('btnEN');
    if (btnDE && btnEN) {
        btnDE.addEventListener('click', () => setLanguage('de'));
        btnEN.addEventListener('click', () => setLanguage('en'));
    }

    const btnMainDE = document.getElementById('btnMainDE');
    const btnMainEN = document.getElementById('btnMainEN');
    if (btnMainDE && btnMainEN) {
        btnMainDE.addEventListener('click', () => setLanguage('de'));
        btnMainEN.addEventListener('click', () => setLanguage('en'));
    }
}

document.addEventListener('DOMContentLoaded', () => {
    setupLanguageToggle();
    const initialLang = document.body.getAttribute('data-lang') || document.documentElement.lang || 'en';
    setLanguage(initialLang);
});
