/*
Flappy Bird Web Inference using ONNX Runtime Web
- JS environment matches src/flappy_bird.py constants (400x600, floor y=554)
- Observation vector matches src/flappy_bird_env.py get_state()
- Model input: obs [batch, 4] float32 -> q_values [batch, 2] float32
*/

const SCREEN_WIDTH = 400;
const SCREEN_HEIGHT = 600;
const GRAVITY = 0.25;
const BIRD_JUMP = -5;
const PIPE_SPEED = 3;
const BASE_PIPE_GAP = 150;
const MIN_PIPE_GAP = 120;
const MAX_PIPE_GAP = 180;
const PIPE_WIDTH = 50;
const BIRD_RADIUS = 15;
const SKY_TOP = '#60a5fa';
const SKY_BOTTOM = '#0f172a';
const GROUND_HEIGHT = 46;
const FLOOR_Y = SCREEN_HEIGHT - GROUND_HEIGHT; // 554, matches src/flappy_bird.py

const GameMode = { AI_ONLY: 'ai_only', AI_DUEL: 'ai_duel', PLAYER_ONLY: 'player_only' };
let gameMode = GameMode.AI_DUEL;

let canvas, ctx;
let lastFrameTime = 0;
let fpsCounter = { frames: 0, lastSec: 0 };

let birdImageAI = null;
let birdImagePlayer = null;
let aiImageLoaded = false;
let playerImageLoaded = false;

function t(key, fallback) {
  return typeof getTranslation === 'function' ? getTranslation(key) : fallback;
}

function loadBirdImages() {
  birdImageAI = new Image();
  birdImageAI.onload = () => { aiImageLoaded = true; };
  birdImageAI.onerror = () => { aiImageLoaded = false; };
  birdImageAI.src = './flappybird.png';

  birdImagePlayer = new Image();
  birdImagePlayer.onload = () => { playerImageLoaded = true; };
  birdImagePlayer.onerror = () => { playerImageLoaded = false; };
  birdImagePlayer.src = './flappybirdblue2.png';
}

class Bird {
  constructor(color = '#fde047', isPlayer = false) {
    this.x = 100;
    this.y = SCREEN_HEIGHT / 2;
    this.velocity = 0;
    this.alive = true;
    this.radius = BIRD_RADIUS;
    this.color = color;
    this.isPlayer = isPlayer;
  }
  jump() { this.velocity = BIRD_JUMP; }
  update() { this.velocity += GRAVITY; this.y += this.velocity; }
  getRect() { return { x: this.x - this.radius, y: this.y - this.radius, w: this.radius * 2, h: this.radius * 2 }; }
  draw() {
    const useImage = this.isPlayer ? playerImageLoaded : aiImageLoaded;
    const birdSprite = this.isPlayer ? birdImagePlayer : birdImageAI;

    if (useImage && birdSprite) {
      const size = this.radius * 2;
      ctx.save();
      const rotation = Math.max(-0.5, Math.min(0.5, this.velocity * 0.1));
      ctx.translate(this.x, this.y);
      ctx.rotate(rotation);
      ctx.drawImage(birdSprite, -size / 2, -size / 2, size, size);
      ctx.restore();
    } else {
      const gradient = ctx.createRadialGradient(this.x, this.y, 4, this.x, this.y, this.radius);
      gradient.addColorStop(0, '#fff59e');
      gradient.addColorStop(1, this.color);
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#111827';
      ctx.beginPath();
      ctx.arc(this.x + 5, this.y - 5, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

class Pipe {
  constructor(gapSize = null, height = null) {
    this.x = SCREEN_WIDTH;
    this.width = PIPE_WIDTH;
    this.gap_size = gapSize ?? (Math.floor(Math.random() * (MAX_PIPE_GAP - MIN_PIPE_GAP + 1)) + MIN_PIPE_GAP);
    if (height == null) {
      const minHeight = 80;
      let maxHeight = Math.floor(SCREEN_HEIGHT - this.gap_size - 80);
      if (maxHeight <= minHeight) maxHeight = minHeight + 50;
      this.height = Math.floor(Math.random() * (maxHeight - minHeight + 1)) + minHeight;
    } else {
      this.height = height;
    }
    this.passedByAI = false;
    this.passedByPlayer = false;
  }
  update() { this.x -= PIPE_SPEED; }
  draw() {
    const capHeight = 20;
    const capWidth = this.width + 10;
    const pipeGradient = ctx.createLinearGradient(this.x, 0, this.x + this.width, 0);
    pipeGradient.addColorStop(0, '#16a34a');
    pipeGradient.addColorStop(0.5, '#22c55e');
    pipeGradient.addColorStop(1, '#166534');
    ctx.fillStyle = pipeGradient;
    ctx.strokeStyle = '#0b2316';
    ctx.fillRect(this.x, 0, this.width, this.height);
    ctx.strokeRect(this.x, 0, this.width, this.height);
    ctx.fillRect(this.x - 5, this.height - capHeight, capWidth, capHeight);
    ctx.strokeRect(this.x - 5, this.height - capHeight, capWidth, capHeight);

    const bottomPipeY = this.height + this.gap_size;
    const bottomPipeHeight = SCREEN_HEIGHT - bottomPipeY;
    ctx.fillRect(this.x, bottomPipeY, this.width, bottomPipeHeight);
    ctx.strokeRect(this.x, bottomPipeY, this.width, bottomPipeHeight);
    ctx.fillRect(this.x - 5, bottomPipeY, capWidth, capHeight);
    ctx.strokeRect(this.x - 5, bottomPipeY, capWidth, capHeight);
  }
  collides(bird) {
    if (!bird) return false;
    const birdRect = bird.getRect();
    const upperRect = { x: this.x, y: 0, w: this.width, h: this.height };
    const lowerY = this.height + this.gap_size;
    const lowerRect = { x: this.x, y: lowerY, w: this.width, h: SCREEN_HEIGHT - lowerY };
    return rectsOverlap(birdRect, upperRect) || rectsOverlap(birdRect, lowerRect);
  }
  isOffScreen() { return this.x + this.width < 0; }
}

class InfiniteMapGenerator {
  constructor() { this.reset(); }
  reset() {
    this.pipe_timer = 0;
    this.next_pipe_interval = 80;
    this.total_pipes_generated = 0;
    this.difficulty_factor = 1.0;
  }
  update(pipes, score) {
    this.pipe_timer += 1;
    this.difficulty_factor = 1.0 + (score * 0.02);
    if (this.pipe_timer >= this.next_pipe_interval) {
      this.generate_pipe(pipes);
      this.pipe_timer = 0;
      this.total_pipes_generated += 1;
    }
  }
  generate_pipe(pipes) {
    const baseSpacing = randInt(200, 350);
    const reduction = Math.min(50, this.difficulty_factor * 10);
    const actualSpacing = Math.max(200, baseSpacing - reduction);
    let targetX = SCREEN_WIDTH;
    if (pipes.length > 0) targetX = Math.max(pipes[pipes.length - 1].x + actualSpacing, SCREEN_WIDTH);
    const pipe = this.create_dynamic_pipe();
    pipe.x = targetX;
    pipes.push(pipe);
    const baseInterval = Math.max(30, 80 - (this.difficulty_factor * 5));
    this.next_pipe_interval = randInt(Math.floor(baseInterval * 0.8), Math.floor(baseInterval * 1.2));
  }
  create_dynamic_pipe() {
    const gapReduction = Math.min(30, this.difficulty_factor * 3);
    let gap = Math.max(MIN_PIPE_GAP, BASE_PIPE_GAP - gapReduction);
    gap += randInt(-10, 10);
    const pattern = this.total_pipes_generated % 5;
    if (pattern === 0) return new Pipe(gap);
    if (pattern === 1) return new Pipe(gap, randInt(50, 120));
    if (pattern === 2) {
      let minH = Math.floor(SCREEN_HEIGHT - gap - 120);
      const maxH = Math.floor(SCREEN_HEIGHT - gap - 50);
      if (minH >= maxH) minH = maxH - 20;
      return new Pipe(gap, randInt(minH, maxH));
    }
    if (pattern === 3) return new Pipe(gap, randInt(120, 200));
    let minH = Math.floor(SCREEN_HEIGHT - gap - 200);
    const maxH = Math.floor(SCREEN_HEIGHT - gap - 120);
    if (minH >= maxH) minH = maxH - 20;
    return new Pipe(gap, randInt(minH, maxH));
  }
}

class Game {
  constructor() {
    this.mode = gameMode;
    this.aiBird = null;
    this.playerBird = null;
    this.pipes = [];
    this.aiScore = 0;
    this.playerScore = 0;
    this.game_over = false;
    this.map_generator = new InfiniteMapGenerator();
    this.startTime = 0;
    this.elapsedTime = 0;
    this.lastActionKey = null;
    this.reset();
  }
  reset() {
    this.pipes = [];
    this.map_generator.reset();
    this.game_over = false;
    this.aiScore = 0;
    this.playerScore = 0;
    this.elapsedTime = 0;
    this.lastActionKey = null;
    if (this.mode === GameMode.AI_ONLY) {
      this.aiBird = new Bird('#fde047', false);
      this.playerBird = null;
    } else if (this.mode === GameMode.AI_DUEL) {
      this.aiBird = new Bird('#fde047', false);
      this.playerBird = new Bird('#34d399', true);
    } else {
      this.aiBird = null;
      this.playerBird = new Bird('#34d399', true);
    }
    for (let i = 0; i < 3; i++) {
      const pipe = new Pipe();
      pipe.x = SCREEN_WIDTH + (i * 250);
      this.pipes.push(pipe);
    }
  }
  start() { this.startTime = Date.now(); }
  update() {
    if (this.game_over) return;
    if (this.aiBird && this.aiBird.alive) this.aiBird.update();
    if (this.playerBird && this.playerBird.alive) this.playerBird.update();
    for (const pipe of this.pipes) {
      pipe.update();
      if (this.aiBird && this.aiBird.alive && !pipe.passedByAI && pipe.x + pipe.width < this.aiBird.x) {
        pipe.passedByAI = true;
        this.aiScore += 1;
      }
      if (this.playerBird && this.playerBird.alive && !pipe.passedByPlayer && pipe.x + pipe.width < this.playerBird.x) {
        pipe.passedByPlayer = true;
        this.playerScore += 1;
      }
      if (this.aiBird && this.aiBird.alive && pipe.collides(this.aiBird)) this.aiBird.alive = false;
      if (this.playerBird && this.playerBird.alive && pipe.collides(this.playerBird)) this.playerBird.alive = false;
    }
    this.pipes = this.pipes.filter((p) => !p.isOffScreen());
    const referenceScore = Math.max(this.aiScore, this.playerScore);
    this.map_generator.update(this.pipes, referenceScore);

    // Ceiling/floor collision matches src/flappy_bird.py (`bird.y < 0 or bird.y > SCREEN_HEIGHT - 46`)
    if (this.aiBird && this.aiBird.alive && (this.aiBird.y < 0 || this.aiBird.y > FLOOR_Y)) {
      this.aiBird.alive = false;
    }
    if (this.playerBird && this.playerBird.alive && (this.playerBird.y < 0 || this.playerBird.y > FLOOR_Y)) {
      this.playerBird.alive = false;
    }

    if (this.startTime > 0) this.elapsedTime = Date.now() - this.startTime;
    const aiDone = !this.aiBird || !this.aiBird.alive;
    const playerDone = !this.playerBird || !this.playerBird.alive;
    if (aiDone && playerDone) this.game_over = true;
  }
  draw(debug = false) {
    const bgGrad = ctx.createLinearGradient(0, 0, 0, SCREEN_HEIGHT);
    bgGrad.addColorStop(0, SKY_TOP);
    bgGrad.addColorStop(1, SKY_BOTTOM);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);

    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    for (let i = 0; i < 12; i++) {
      const x = (i * 33 + (Date.now() * 0.02) % SCREEN_WIDTH) % SCREEN_WIDTH;
      const y = 60 + (i * 25) % (SCREEN_HEIGHT - 200);
      ctx.beginPath();
      ctx.arc(x, y, 1.6, 0, Math.PI * 2);
      ctx.fill();
    }

    for (const pipe of this.pipes) pipe.draw();

    const groundGrad = ctx.createLinearGradient(0, FLOOR_Y, 0, SCREEN_HEIGHT);
    groundGrad.addColorStop(0, '#374151');
    groundGrad.addColorStop(1, '#111827');
    ctx.fillStyle = groundGrad;
    ctx.fillRect(0, FLOOR_Y, SCREEN_WIDTH, GROUND_HEIGHT);

    ctx.strokeStyle = '#1f2937';
    ctx.beginPath();
    ctx.moveTo(0, SCREEN_HEIGHT - 1);
    ctx.lineTo(SCREEN_WIDTH, SCREEN_HEIGHT - 1);
    ctx.stroke();

    if (this.aiBird && this.aiBird.alive) this.aiBird.draw();
    if (this.playerBird && this.playerBird.alive) this.playerBird.draw();

    if (debug) {
      const birdForDebug = this.aiBird ?? this.playerBird;
      const nextPipe = this.nextPipe(birdForDebug);
      if (nextPipe) {
        const gapCenter = nextPipe.height + (nextPipe.gap_size / 2);
        ctx.strokeStyle = '#60a5fa';
        ctx.beginPath();
        ctx.moveTo(nextPipe.x, gapCenter);
        ctx.lineTo(nextPipe.x + nextPipe.width, gapCenter);
        ctx.stroke();
      }
    }
  }
  nextPipe(bird) {
    const bx = bird ? bird.x : (this.aiBird ? this.aiBird.x : (this.playerBird ? this.playerBird.x : 0));
    for (const pipe of this.pipes) {
      if (pipe.x + pipe.width > bx) return pipe;
    }
    return null;
  }
}

function rectsOverlap(a, b) {
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}
function randInt(min, max) { return Math.floor(Math.random() * (max - min + 1)) + min; }

let session = null;
let modelReady = false;
let modelState = 'init'; // 'init' | 'loading' | 'ready' | 'error'

function refreshModelStatus() {
  const keyMap = {
    init: ['initializing_nn', 'Initializing Neural Network...', false],
    loading: ['model_loading', 'Loading AI model...', false],
    ready: ['model_ready', 'AI model ready!', true],
    error: ['model_failed', 'Failed to load AI model', false],
  };
  const [key, fallback, ready] = keyMap[modelState] || keyMap.init;
  updateModelStatus(t(key, fallback), ready);
}

async function loadModel() {
  try {
    modelState = 'loading';
    refreshModelStatus();
    session = await ort.InferenceSession.create('./flappy_bird_dqn.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });
    modelReady = true;
    modelState = 'ready';
    refreshModelStatus();
  } catch (err) {
    modelState = 'error';
    refreshModelStatus();
    console.error(err);
  }
}

function updateModelStatus(message, ready) {
  const statusElement = document.getElementById('modelStatus');
  const indicatorElement = document.getElementById('statusIndicator');
  const container = document.getElementById('modelStatusContainer');
  if (statusElement) statusElement.textContent = message;
  if (indicatorElement) {
    indicatorElement.classList.toggle('ready', Boolean(ready));
  }
  if (container) {
    container.classList.toggle('ready', Boolean(ready));
  }
}

function getAIState(gameObj) {
  const bird = gameObj.aiBird;
  if (!bird) return new Float32Array([0, 0, 1, 0]);
  const nextPipe = gameObj.nextPipe(bird);
  let horizontalDistance, verticalDistance;
  if (!nextPipe) {
    horizontalDistance = SCREEN_WIDTH;
    verticalDistance = bird.y - (SCREEN_HEIGHT / 2);
  } else {
    horizontalDistance = nextPipe.x - bird.x;
    const gapCenter = nextPipe.height + (nextPipe.gap_size / 2);
    verticalDistance = bird.y - gapCenter;
  }
  return new Float32Array([
    bird.y / SCREEN_HEIGHT,
    bird.velocity / 10.0,
    horizontalDistance / SCREEN_WIDTH,
    verticalDistance / SCREEN_HEIGHT
  ]);
}

async function chooseAction(state) {
  if (!modelReady || !session) return 0;
  const tensor = new ort.Tensor('float32', state, [1, 4]);
  const outputs = await session.run({ obs: tensor });
  const q = outputs.q_values.data;
  return q[1] > q[0] ? 1 : 0;
}

let game = new Game();
let running = false;
let hasPaused = false;
let speedMultiplier = 1;
let speedAccumulator = 0;
let episode = 1;

function setSimSpeed(v) {
  const speedControl = document.getElementById('speed');
  const speedValue = document.getElementById('speedValue');
  const minVal = speedControl ? parseFloat(speedControl.min || '0.25') : 0.25;
  const maxVal = speedControl ? parseFloat(speedControl.max || '5') : 5;
  const parsed = parseFloat(v);
  const clamped = Number.isNaN(parsed) ? 1 : Math.max(minVal, Math.min(parsed, maxVal));

  speedMultiplier = clamped;
  window.speedMultiplier = clamped;

  if (speedControl) speedControl.value = clamped;
  if (speedValue) speedValue.textContent = `${parseFloat(clamped.toFixed(2))}x`;

  const chipMap = { 0.25: 'speed025', 0.5: 'speed05', 1: 'speed1', 2: 'speed2', 3: 'speed3', 5: 'speed5' };
  Object.values(chipMap).forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.classList.remove('chip-active');
    const settingsEl = document.getElementById(`${id}_settings`);
    if (settingsEl) settingsEl.classList.remove('chip-active');
  });
  const activeId = chipMap[clamped];
  if (activeId) {
    const el = document.getElementById(activeId);
    if (el) el.classList.add('chip-active');
    const settingsEl = document.getElementById(`${activeId}_settings`);
    if (settingsEl) settingsEl.classList.add('chip-active');
  }
}
window.setSimSpeed = setSimSpeed;

function modeLabelStart() {
  if (gameMode === GameMode.AI_ONLY) return t('start_ai_only', '▶ Start AI Only');
  if (gameMode === GameMode.AI_DUEL) return t('start_ai_duel', '▶ Start AI Duel');
  return t('start_solo', '▶ Start Solo');
}
function modeLabelPause() {
  if (gameMode === GameMode.AI_ONLY) return t('pause_ai_only', '⏸ Pause (AI Only)');
  if (gameMode === GameMode.AI_DUEL) return t('pause_ai_duel', '⏸ Pause (AI Duel)');
  return t('pause_solo', '⏸ Pause (Solo)');
}
function modeLabelResume() {
  if (gameMode === GameMode.AI_ONLY) return t('resume_ai_only', '▶ Resume (AI Only)');
  if (gameMode === GameMode.AI_DUEL) return t('resume_ai_duel', '▶ Resume (AI Duel)');
  return t('resume_solo', '▶ Resume (Solo)');
}

function refreshStartButton() {
  const btnStart = document.getElementById('btnStart');
  if (!btnStart) return;
  const isCompact = btnStart.classList.contains('btn-square');
  if (game.game_over) {
    btnStart.title = t('restart_round', 'Restart');
    btnStart.textContent = isCompact ? '🔄' : t('restart_round', '🔄 Start Again');
  } else if (running) {
    btnStart.title = modeLabelPause();
    btnStart.textContent = isCompact ? '⏸' : modeLabelPause();
  } else if (hasPaused) {
    btnStart.title = modeLabelResume();
    btnStart.textContent = isCompact ? '▶' : modeLabelResume();
  } else {
    btnStart.title = modeLabelStart();
    btnStart.textContent = isCompact ? '▶' : modeLabelStart();
  }
}

function updateUI() {
  const aiScoreElement = document.getElementById('aiScore');
  const playerScoreElement = document.getElementById('playerScore');
  if (aiScoreElement) aiScoreElement.textContent = game.aiBird ? game.aiScore : 0;
  if (playerScoreElement) playerScoreElement.textContent = game.playerBird ? game.playerScore : 0;

  const timerElement = document.getElementById('timer');
  if (timerElement) {
    const seconds = Math.floor(game.elapsedTime / 1000);
    timerElement.textContent = `${seconds}s`;
  }
  const episodeElement = document.getElementById('episode');
  if (episodeElement) episodeElement.textContent = episode;

  const actionElement = document.getElementById('action');
  if (actionElement) {
    if (game.mode === GameMode.PLAYER_ONLY || !game.lastActionKey) {
      actionElement.textContent = '–';
    } else {
      const fallbacks = { action_jump: 'Jump', action_wait: 'Wait', action_waiting_model: 'Waiting' };
      actionElement.textContent = t(game.lastActionKey, fallbacks[game.lastActionKey] || '–');
    }
  }
}

function showGameOverOverlay() {
  const overlay = document.getElementById('gameOverlay');
  const finalScore = document.getElementById('finalScore');
  const finalTime = document.getElementById('finalTime');
  const finalAIScore = document.getElementById('finalAIScore');
  const finalPlayerScore = document.getElementById('finalPlayerScore');
  const finalWinner = document.getElementById('finalWinner');
  const duelBlock = document.getElementById('duelBlock');
  const soloBlock = document.getElementById('soloBlock');
  if (!overlay) return;

  const seconds = Math.floor(game.elapsedTime / 1000);
  if (finalTime) finalTime.textContent = `${seconds}s`;

  if (game.mode === GameMode.AI_DUEL) {
    if (finalAIScore) finalAIScore.textContent = game.aiScore;
    if (finalPlayerScore) finalPlayerScore.textContent = game.playerScore;
    if (finalWinner) {
      if (game.aiScore > game.playerScore) finalWinner.textContent = t('winner_ai', 'Winner: AI');
      else if (game.playerScore > game.aiScore) finalWinner.textContent = t('winner_player', 'Winner: Player');
      else finalWinner.textContent = t('draw', 'Draw');
    }
    if (duelBlock) duelBlock.style.display = 'flex';
    if (soloBlock) soloBlock.style.display = 'none';
  } else if (game.mode === GameMode.AI_ONLY) {
    if (finalScore) finalScore.textContent = game.aiScore;
    if (duelBlock) duelBlock.style.display = 'none';
    if (soloBlock) soloBlock.style.display = 'flex';
  } else {
    if (finalScore) finalScore.textContent = game.playerScore;
    if (duelBlock) duelBlock.style.display = 'none';
    if (soloBlock) soloBlock.style.display = 'flex';
  }
  overlay.classList.add('show');
}

function hideGameOverOverlay() {
  const overlay = document.getElementById('gameOverlay');
  if (overlay) overlay.classList.remove('show');
}

function reset() {
  hasPaused = false;
  speedAccumulator = 0;
  game = new Game();
  game.mode = gameMode;
  game.reset();
  hideGameOverOverlay();
  updateUI();
  refreshStartButton();
}

async function step() {
  if (!running) return;
  const now = performance.now();
  lastFrameTime = now;
  if (Math.floor(now / 1000) !== fpsCounter.lastSec) {
    const fpsElement = document.getElementById('fps');
    if (fpsElement) fpsElement.textContent = `${fpsCounter.frames}`;
    fpsCounter.frames = 0;
    fpsCounter.lastSec = Math.floor(now / 1000);
  }
  fpsCounter.frames++;

  speedAccumulator += speedMultiplier;
  let updates = Math.floor(speedAccumulator);
  if (updates > 20) updates = 20;

  for (let i = 0; i < updates; i++) {
    if ((game.mode === GameMode.AI_ONLY || game.mode === GameMode.AI_DUEL) && game.aiBird && game.aiBird.alive) {
      if (!modelReady || !session) {
        game.lastActionKey = 'action_waiting_model';
      } else {
        const state = getAIState(game);
        const action = await chooseAction(state);
        if (action === 1) {
          game.aiBird.jump();
          game.lastActionKey = 'action_jump';
        } else {
          game.lastActionKey = 'action_wait';
        }
      }
    }
    game.update();
    if (game.game_over) {
      running = false;
      hasPaused = false;
      episode += 1;
      showGameOverOverlay();
      refreshStartButton();
      break;
    }
  }
  speedAccumulator -= Math.floor(speedAccumulator);

  updateUI();
  game.draw(false);
  if (running) requestAnimationFrame(step);
}

function playerJump() {
  if (!game.playerBird || !game.playerBird.alive) return;
  game.playerBird.jump();
}

function setupEventHandlers() {
  const btnStart = document.getElementById('btnStart');
  if (btnStart) {
    refreshStartButton();
    btnStart.addEventListener('click', async () => {
      if ((gameMode === GameMode.AI_ONLY || gameMode === GameMode.AI_DUEL) && !modelReady) {
        await loadModel();
      }
      if (!running && !game.game_over) {
        running = true;
        hasPaused = false;
        game.start();
        refreshStartButton();
        requestAnimationFrame(step);
      } else if (!running && game.game_over) {
        reset();
        running = true;
        game.start();
        refreshStartButton();
        requestAnimationFrame(step);
      } else if (running) {
        running = false;
        hasPaused = true;
        refreshStartButton();
      }
    });
  }

  const btnReset = document.getElementById('btnReset');
  if (btnReset) {
    btnReset.addEventListener('click', () => {
      running = false;
      reset();
      game.draw(false);
    });
  }

  const speedControl = document.getElementById('speed');
  if (speedControl) {
    speedControl.addEventListener('input', (e) => setSimSpeed(e.target.value));
  }

  const speedPresets = [
    ['speed025', 0.25],
    ['speed05', 0.5],
    ['speed1', 1],
    ['speed2', 2],
    ['speed3', 3],
    ['speed5', 5],
  ];
  for (const [id, val] of speedPresets) {
    const btn = document.getElementById(id);
    if (btn) btn.addEventListener('click', () => setSimSpeed(val));
  }

  const btnModeAIOnly = document.getElementById('modeAIOnly');
  const btnModeAIDuel = document.getElementById('modeAIDuel');
  const btnModePlayerOnly = document.getElementById('modePlayerOnly');

  function refreshModeButtons() {
    if (!btnModeAIOnly || !btnModeAIDuel || !btnModePlayerOnly) return;
    const active = 'btn-primary';
    const inactive = 'btn-secondary';
    [btnModeAIOnly, btnModeAIDuel, btnModePlayerOnly].forEach((b) => {
      b.classList.remove(active);
      b.classList.add(inactive);
    });
    if (gameMode === GameMode.AI_ONLY) {
      btnModeAIOnly.classList.add(active);
      btnModeAIOnly.classList.remove(inactive);
    } else if (gameMode === GameMode.AI_DUEL) {
      btnModeAIDuel.classList.add(active);
      btnModeAIDuel.classList.remove(inactive);
    } else {
      btnModePlayerOnly.classList.add(active);
      btnModePlayerOnly.classList.remove(inactive);
    }
    refreshStartButton();
  }

  if (btnModeAIOnly && btnModeAIDuel && btnModePlayerOnly) {
    btnModeAIOnly.addEventListener('click', async () => {
      if (gameMode === GameMode.AI_ONLY) return;
      running = false;
      gameMode = GameMode.AI_ONLY;
      if (!modelReady) await loadModel();
      reset();
      game.draw(false);
      refreshModeButtons();
    });
    btnModeAIDuel.addEventListener('click', async () => {
      if (gameMode === GameMode.AI_DUEL) return;
      running = false;
      gameMode = GameMode.AI_DUEL;
      if (!modelReady) await loadModel();
      reset();
      game.draw(false);
      refreshModeButtons();
    });
    btnModePlayerOnly.addEventListener('click', () => {
      if (gameMode === GameMode.PLAYER_ONLY) return;
      running = false;
      gameMode = GameMode.PLAYER_ONLY;
      reset();
      game.draw(false);
      refreshModeButtons();
    });
    refreshModeButtons();
  }

  // Single keydown handler (no duplicate window+document listeners)
  document.addEventListener('keydown', (e) => {
    const ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.isContentEditable)) return;

    if (e.code === 'Space' || e.code === 'ArrowUp') {
      e.preventDefault();
      if (gameMode === GameMode.PLAYER_ONLY || gameMode === GameMode.AI_DUEL) {
        playerJump();
      }
    } else if (e.code === 'KeyQ') {
      setSimSpeed(0.25);
    } else if (e.code === 'KeyW') {
      setSimSpeed(0.5);
    }
  });

  const gameCanvas = document.getElementById('game');
  if (gameCanvas) {
    gameCanvas.addEventListener('mousedown', playerJump);
    gameCanvas.addEventListener('touchstart', (e) => {
      e.preventDefault();
      playerJump();
    }, { passive: false });
  }
}

function initCanvas() {
  canvas = document.getElementById('game');
  canvas.width = SCREEN_WIDTH;
  canvas.height = SCREEN_HEIGHT;
  ctx = canvas.getContext('2d');
  game.draw(false);
  updateUI();
}

function setupModalHandlers() {
  const readmeBtn = document.getElementById('readmeBtn');
  const modal = document.getElementById('readmeModal');
  const closeModal = document.getElementById('closeModal');

  if (readmeBtn && modal && closeModal) {
    readmeBtn.addEventListener('click', () => {
      modal.style.display = 'flex';
      document.body.style.overflow = 'hidden';
      modal.offsetHeight;
      requestAnimationFrame(() => modal.classList.add('show'));
    });

    const closeModalFunction = () => {
      modal.classList.remove('show');
      setTimeout(() => {
        if (!modal.classList.contains('show')) {
          modal.style.display = 'none';
          document.body.style.overflow = '';
        }
      }, 400);
    };

    closeModal.addEventListener('click', closeModalFunction);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModalFunction();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal.classList.contains('show')) closeModalFunction();
    });
  }
}

window.onLanguageChanged = () => {
  refreshModelStatus();
  refreshStartButton();
  updateUI();
  if (game.game_over) showGameOverOverlay();
};

window.addEventListener('load', async () => {
  loadBirdImages();
  initCanvas();
  setupEventHandlers();
  setupModalHandlers();
  setSimSpeed(1);
  if (!modelReady) {
    await loadModel();
  }
});
