/*
Flappy Bird Web Inference using ONNX Runtime Web
- JS environment matches src/flappy_bird.py constants
- Observation vector exactly matches src/flappy_bird_env.get_state()
- Model expected input: [batch, 4] float32 -> output q_values [batch,2]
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
// Enhanced visual theme constants (cosmetic only)
const SKY_TOP = '#60a5fa';
const SKY_BOTTOM = '#0f172a';
const GROUND_HEIGHT = 40;

// Three Game modes
const GameMode = { AI_ONLY: 'ai_only', AI_DUEL: 'ai_duel', PLAYER_ONLY: 'player_only' };
let gameMode = GameMode.AI_DUEL; // default: AI vs Player

let canvas, ctx;
let lastFrameTime = 0; // ms
let fpsCounter = { frames: 0, lastSec: 0 };

// Bird sprite images
let birdImageAI = null;
let birdImagePlayer = null;
let aiImageLoaded = false;
let playerImageLoaded = false;

// Load the bird sprites
function loadBirdImages() {
  // Load AI bird sprite (yellow/orange)
  birdImageAI = new Image();
  birdImageAI.onload = () => {
    aiImageLoaded = true;
    console.log('AI bird sprite loaded successfully');
  };
  birdImageAI.onerror = () => {
    console.warn('Failed to load AI bird sprite, using fallback rendering');
    aiImageLoaded = false;
  };
  birdImageAI.src = './flappybird.png';

  // Load Player bird sprite (blue)
  birdImagePlayer = new Image();
  birdImagePlayer.onload = () => {
    playerImageLoaded = true;
    console.log('Player bird sprite loaded successfully');
  };
  birdImagePlayer.onerror = () => {
    console.warn('Failed to load player bird sprite, using fallback rendering');
    playerImageLoaded = false;
  };
  birdImagePlayer.src = './flappybirdblue2.png';
}

class Bird {
  constructor(color = '#fde047', isPlayer = false) {
    this.x = 100;
    this.y = SCREEN_HEIGHT / 2;
    this.velocity = 0;
    this.alive = true;
    this.radius = BIRD_RADIUS;
    this.color = color; // allows player (green) vs AI (yellow)
    this.isPlayer = isPlayer; // determines which sprite to use
  }
  jump() { this.velocity = BIRD_JUMP; }
  update() { this.velocity += GRAVITY; this.y += this.velocity; }
  getRect() { return { x: this.x - this.radius, y: this.y - this.radius, w: this.radius * 2, h: this.radius * 2 }; }
  draw() {
    // Choose the appropriate sprite based on bird type
    const useImage = this.isPlayer ? playerImageLoaded : aiImageLoaded;
    const birdSprite = this.isPlayer ? birdImagePlayer : birdImageAI;
    
    if (useImage && birdSprite) {
      // Draw the bird sprite image
      const size = this.radius * 2;
      ctx.save();
      
      // Optional: Add rotation based on velocity for more realistic movement
      const rotation = Math.max(-0.5, Math.min(0.5, this.velocity * 0.1));
      ctx.translate(this.x, this.y);
      ctx.rotate(rotation);
      
      // Draw the image centered
      ctx.drawImage(birdSprite, -size/2, -size/2, size, size);
      
      ctx.restore();
    } else {
      // Fallback: Gradient body fill (visual only)
      const gradient = ctx.createRadialGradient(this.x, this.y, 4, this.x, this.y, this.radius);
      gradient.addColorStop(0, '#fff59e');
      gradient.addColorStop(1, this.color);
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
      ctx.fill();
      // Eye
      ctx.fillStyle = '#111827';
      ctx.beginPath();
      ctx.arc(this.x + 5, this.y - 5, 3, 0, Math.PI * 2);
      ctx.fill();
      // Small wing animation (visual only)
      const t = Date.now() * 0.004;
      const wingOffset = Math.sin(t) * 3;
      ctx.fillStyle = 'rgba(17,24,39,0.8)';
      ctx.beginPath();
      ctx.moveTo(this.x - 6, this.y + wingOffset);
      ctx.lineTo(this.x - 15, this.y + 6 + wingOffset);
      ctx.lineTo(this.x - 6, this.y + 10 + wingOffset);
      ctx.closePath();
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
      let minHeight = 80;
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
    // Stylized pipes with gradient fill (visual only)
    const capHeight = 20; const capWidth = this.width + 10;
    const pipeGradient = ctx.createLinearGradient(this.x, 0, this.x + this.width, 0);
    pipeGradient.addColorStop(0, '#16a34a');
    pipeGradient.addColorStop(0.5, '#22c55e');
    pipeGradient.addColorStop(1, '#166534');
    ctx.fillStyle = pipeGradient;
    // Top pipe
    ctx.fillRect(this.x, 0, this.width, this.height);
    ctx.strokeStyle = '#0b2316';
    ctx.strokeRect(this.x, 0, this.width, this.height);
    ctx.fillRect(this.x - 5, this.height - capHeight, capWidth, capHeight);
    ctx.strokeRect(this.x - 5, this.height - capHeight, capWidth, capHeight);
    // Bottom pipe
    const bottomPipeY = this.height + this.gap_size;
    const bottomPipeHeight = SCREEN_HEIGHT - bottomPipeY;
    ctx.fillRect(this.x, bottomPipeY, this.width, bottomPipeHeight);
    ctx.strokeRect(this.x, bottomPipeY, this.width, bottomPipeHeight);
    ctx.fillRect(this.x - 5, bottomPipeY, capWidth, capHeight);
    ctx.strokeRect(this.x - 5, bottomPipeY, capWidth, capHeight);
    // Specular highlight (subtle)
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    ctx.fillRect(this.x + 3, 0, 4, this.height);
    ctx.fillRect(this.x + 3, bottomPipeY, 4, bottomPipeHeight);
  }
  // Collision detection with the bird (functional, non-visual)
  collides(bird) {
    if (!bird) return false;
    const birdRect = bird.getRect();
    // Upper pipe rectangle
    const upperRect = { x: this.x, y: 0, w: this.width, h: this.height };
    // Lower pipe rectangle
    const lowerY = this.height + this.gap_size;
    const lowerRect = { x: this.x, y: lowerY, w: this.width, h: SCREEN_HEIGHT - lowerY };
    return rectsOverlap(birdRect, upperRect) || rectsOverlap(birdRect, lowerRect);
  }
  // Off-screen check used to prune pipes (functional)
  isOffScreen() { return this.x + this.width < 0; }
}

class InfiniteMapGenerator {
  constructor() { this.reset(); }
  reset() { this.pipe_timer = 0; this.next_pipe_interval = 80; this.total_pipes_generated = 0; this.difficulty_factor = 1.0; }
  update(pipes, score) {
    this.pipe_timer += 1;
    this.difficulty_factor = 1.0 + (score * 0.02);
    if (this.pipe_timer >= this.next_pipe_interval) { this.generate_pipe(pipes); this.pipe_timer = 0; this.total_pipes_generated += 1; }
  }
  generate_pipe(pipes) {
    const baseSpacing = randInt(200, 350);
    const reduction = Math.min(50, this.difficulty_factor * 10);
    const actualSpacing = Math.max(200, baseSpacing - reduction);
    let targetX = SCREEN_WIDTH; if (pipes.length > 0) targetX = Math.max(pipes[pipes.length - 1].x + actualSpacing, SCREEN_WIDTH);
    const pipe = this.create_dynamic_pipe(); pipe.x = targetX; pipes.push(pipe);
    const baseInterval = Math.max(30, 80 - (this.difficulty_factor * 5));
    this.next_pipe_interval = randInt(Math.floor(baseInterval * 0.8), Math.floor(baseInterval * 1.2));
  }
  create_dynamic_pipe() {
    const gapReduction = Math.min(30, this.difficulty_factor * 3);
    let gap = Math.max(MIN_PIPE_GAP, BASE_PIPE_GAP - gapReduction); gap += randInt(-10, 10);
    const pattern = this.total_pipes_generated % 5;
    if (pattern === 0) return new Pipe(gap);
    if (pattern === 1) return new Pipe(gap, randInt(50, 120));
    if (pattern === 2) { let minH = Math.floor(SCREEN_HEIGHT - gap - 120); let maxH = Math.floor(SCREEN_HEIGHT - gap - 50); if (minH >= maxH) minH = maxH - 20; return new Pipe(gap, randInt(minH, maxH)); }
    if (pattern === 3) return new Pipe(gap, randInt(120, 200));
    let minH = Math.floor(SCREEN_HEIGHT - gap - 200); let maxH = Math.floor(SCREEN_HEIGHT - gap - 120); if (minH >= maxH) minH = maxH - 20; return new Pipe(gap, randInt(minH, maxH));
  }
}

class Game {
  constructor() {
    this.mode = gameMode; // snapshot of current mode
    this.aiBird = null; this.playerBird = null;
    this.pipes = []; this.aiScore = 0; this.playerScore = 0; this.game_over = false;
    this.map_generator = new InfiniteMapGenerator();
    this.startTime = 0; this.elapsedTime = 0; this.lastAction = '–';
    this.reset();
  }
  reset() {
    this.pipes = []; this.map_generator.reset(); this.game_over = false; this.aiScore = 0; this.playerScore = 0; this.elapsedTime = 0; this.lastAction = '–';
    // setup birds per mode
    if (this.mode === GameMode.AI_ONLY) { this.aiBird = new Bird('#fde047', false); this.playerBird = null; }
    else if (this.mode === GameMode.AI_DUEL) { this.aiBird = new Bird('#fde047', false); this.playerBird = new Bird('#34d399', true); }
    else { this.aiBird = null; this.playerBird = new Bird('#34d399', true); }
    for (let i = 0; i < 3; i++) { const pipe = new Pipe(); pipe.x = SCREEN_WIDTH + (i * 250); this.pipes.push(pipe); }
  }
  start() { this.startTime = Date.now(); }
  update() {
    if (this.game_over) return;
    if (this.aiBird && this.aiBird.alive) this.aiBird.update();
    if (this.playerBird && this.playerBird.alive) this.playerBird.update();
    for (const pipe of this.pipes) {
      pipe.update();
      if (this.aiBird && this.aiBird.alive && !pipe.passedByAI && pipe.x + pipe.width < this.aiBird.x) { pipe.passedByAI = true; this.aiScore += 1; }
      if (this.playerBird && this.playerBird.alive && !pipe.passedByPlayer && pipe.x + pipe.width < this.playerBird.x) { pipe.passedByPlayer = true; this.playerScore += 1; }
      if (this.aiBird && this.aiBird.alive && pipe.collides(this.aiBird)) { this.aiBird.alive = false; }
      if (this.playerBird && this.playerBird.alive && pipe.collides(this.playerBird)) { this.playerBird.alive = false; }
    }
    this.pipes = this.pipes.filter(p => !p.isOffScreen());
    const referenceScore = Math.max(this.aiScore, this.playerScore);
    this.map_generator.update(this.pipes, referenceScore);
    if (this.aiBird && this.aiBird.alive && (this.aiBird.y - this.aiBird.radius < 0 || this.aiBird.y + this.aiBird.radius > SCREEN_HEIGHT)) this.aiBird.alive = false;
    if (this.playerBird && this.playerBird.alive && (this.playerBird.y - this.playerBird.radius < 0 || this.playerBird.y + this.playerBird.radius > SCREEN_HEIGHT)) this.playerBird.alive = false;
    if (this.startTime > 0) this.elapsedTime = Date.now() - this.startTime;
    const aiDone = !this.aiBird || !this.aiBird.alive; const playerDone = !this.playerBird || !this.playerBird.alive; if (aiDone && playerDone) this.game_over = true;
  }
  draw(debug=false) {
    // Sky gradient background (visual only)
    const bgGrad = ctx.createLinearGradient(0, 0, 0, SCREEN_HEIGHT);
    bgGrad.addColorStop(0, SKY_TOP);
    bgGrad.addColorStop(1, SKY_BOTTOM);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);

    // Parallax stars/clouds (super light-weight)
    ctx.fillStyle = 'rgba(255,255,255,0.06)';
    for (let i = 0; i < 12; i++) {
      const x = (i * 33 + (Date.now() * 0.02) % SCREEN_WIDTH) % SCREEN_WIDTH;
      const y = 60 + (i * 25) % (SCREEN_HEIGHT - 200);
      ctx.beginPath(); ctx.arc(x, y, 1.6, 0, Math.PI * 2); ctx.fill();
    }

    // Pipes
    for (const pipe of this.pipes) pipe.draw();

    // Ground strip (visual only)
    const groundGrad = ctx.createLinearGradient(0, SCREEN_HEIGHT - GROUND_HEIGHT, 0, SCREEN_HEIGHT);
    groundGrad.addColorStop(0, '#374151');
    groundGrad.addColorStop(1, '#111827');
    ctx.fillStyle = groundGrad;
    ctx.fillRect(0, SCREEN_HEIGHT - GROUND_HEIGHT, SCREEN_WIDTH, GROUND_HEIGHT);

    // Baseline
    ctx.strokeStyle = '#1f2937'; ctx.beginPath(); ctx.moveTo(0, SCREEN_HEIGHT-1); ctx.lineTo(SCREEN_WIDTH, SCREEN_HEIGHT-1); ctx.stroke();

    // Birds
    if (this.aiBird && this.aiBird.alive) this.aiBird.draw();
    if (this.playerBird && this.playerBird.alive) this.playerBird.draw();

    // Debug guide line
    if (debug) {
      const birdForDebug = this.aiBird ?? this.playerBird; const nextPipe = this.nextPipe(birdForDebug);
      if (nextPipe) { const gapCenter = nextPipe.height + (nextPipe.gap_size/2); ctx.strokeStyle = '#60a5fa'; ctx.beginPath(); ctx.moveTo(nextPipe.x, gapCenter); ctx.lineTo(nextPipe.x + nextPipe.width, gapCenter); ctx.stroke(); }
    }

    // Game over banner
    if (this.game_over) { ctx.fillStyle = '#fca5a5'; ctx.font = 'bold 24px ui-sans-serif, system-ui'; ctx.fillText('Round Over', SCREEN_WIDTH/2 - 80, SCREEN_HEIGHT/2); }
  }
  // Restore missing helper used by AI and debug overlay
  nextPipe(bird) {
    const bx = bird ? bird.x : (this.aiBird ? this.aiBird.x : (this.playerBird ? this.playerBird.x : 0));
    for (const pipe of this.pipes) { if (pipe.x + pipe.width > bx) return pipe; }
    return null;
  }
}

// Utilities
function rectsOverlap(a, b) {
  return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
}
function randInt(min, max) { return Math.floor(Math.random() * (max - min + 1)) + min; }

// Inference session
let session = null; let modelReady = false;
async function loadModel() {
  try {
    updateModelStatus('Loading AI model...', false);
    session = await ort.InferenceSession.create('./flappy_bird_dqn.onnx', { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    modelReady = true; updateModelStatus('AI model ready!', true); console.log('ONNX model loaded successfully');
  } catch (err) { updateModelStatus('Failed to load AI model', false); console.error(err); }
}
function updateModelStatus(message, ready) {
  const statusElement = document.getElementById('modelStatus');
  const indicatorElement = document.getElementById('statusIndicator');
  const container = document.getElementById('modelStatusContainer');
  if (statusElement) statusElement.textContent = message;
  if (indicatorElement) { if (ready) { indicatorElement.classList.add('ready'); if (container) container.classList.add('ready'); } else { indicatorElement.classList.remove('ready'); if (container) container.classList.remove('ready'); } }
}

// AI state from AI bird only (player hidden for AI)
function getAIState(game) {
  const bird = game.aiBird; if (!bird) return new Float32Array([0,0,1,0]);
  const nextPipe = game.nextPipe(bird);
  let horizontalDistance, verticalDistance, gapY;
  if (!nextPipe) { horizontalDistance = SCREEN_WIDTH; gapY = SCREEN_HEIGHT / 2; verticalDistance = bird.y - gapY; }
  else { horizontalDistance = nextPipe.x - bird.x; const gapCenter = nextPipe.height + (nextPipe.gap_size / 2); gapY = gapCenter; verticalDistance = bird.y - gapY; }
  return new Float32Array([ bird.y / SCREEN_HEIGHT, bird.velocity / 10.0, horizontalDistance / SCREEN_WIDTH, verticalDistance / SCREEN_HEIGHT ]);
}
async function chooseAction(state) {
  if (!modelReady || !session) return 0; const tensor = new ort.Tensor('float32', state, [1, 4]);
  const outputs = await session.run({ obs: tensor }); const q = outputs.q_values.data; return q[1] > q[0] ? 1 : 0;
}

// Game loop
let game = new Game(); let running = false; let speedMultiplier = 1; let speedAccumulator = 0; let episode = 1;

function modeLabelStart() {
  if (gameMode === GameMode.AI_ONLY) return '▶ Start AI Only';
  if (gameMode === GameMode.AI_DUEL) return '▶ Start AI Duel';
  return '▶ Start Solo';
}
function modeLabelPause() {
  if (gameMode === GameMode.AI_ONLY) return '⏸ Pause (AI Only)';
  if (gameMode === GameMode.AI_DUEL) return '⏸ Pause (AI Duel)';
  return '⏸ Pause (Solo)';
}
function modeLabelResume() {
  if (gameMode === GameMode.AI_ONLY) return '▶ Resume (AI Only)';
  if (gameMode === GameMode.AI_DUEL) return '▶ Resume (AI Duel)';
  return '▶ Resume (Solo)';
}

function updateUI() {
  const aiScoreElement = document.getElementById('aiScore');
  const playerScoreElement = document.getElementById('playerScore');
  if (aiScoreElement) aiScoreElement.textContent = game.aiBird ? game.aiScore : 0;
  if (playerScoreElement) playerScoreElement.textContent = game.playerBird ? game.playerScore : 0;
  const timerElement = document.getElementById('timer'); if (timerElement) { const seconds = Math.floor(game.elapsedTime / 1000); timerElement.textContent = `${seconds}s`; }
  const episodeElement = document.getElementById('episode'); if (episodeElement) episodeElement.textContent = episode;
  const actionElement = document.getElementById('action'); if (actionElement) actionElement.textContent = (game.mode === GameMode.PLAYER_ONLY) ? '–' : game.lastAction;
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
  const seconds = Math.floor(game.elapsedTime / 1000); if (finalTime) finalTime.textContent = `${seconds}s`;
  if (game.mode === GameMode.AI_DUEL) {
    if (finalAIScore) finalAIScore.textContent = game.aiScore;
    if (finalPlayerScore) finalPlayerScore.textContent = game.playerScore;
    if (finalWinner) {
      if (game.aiScore > game.playerScore) finalWinner.textContent = getTranslation('winner_ai');
      else if (game.playerScore > game.aiScore) finalWinner.textContent = getTranslation('winner_player');
      else finalWinner.textContent = getTranslation('draw');
    }
    if (duelBlock) duelBlock.style.display = 'flex'; if (soloBlock) soloBlock.style.display = 'none';
  } else if (game.mode === GameMode.AI_ONLY) {
    if (finalScore) finalScore.textContent = game.aiScore;
    if (duelBlock) duelBlock.style.display = 'none'; if (soloBlock) soloBlock.style.display = 'flex';
  } else { // PLAYER_ONLY
    if (finalScore) finalScore.textContent = game.playerScore;
    if (duelBlock) duelBlock.style.display = 'none'; if (soloBlock) soloBlock.style.display = 'flex';
  }
  overlay.classList.add('show');
}
function hideGameOverOverlay() { const overlay = document.getElementById('gameOverlay'); if (overlay) overlay.classList.remove('show'); }

function reset() {
  game = new Game(); game.mode = gameMode; game.reset(); hideGameOverOverlay(); updateUI();
}

async function step() {
  if (!running) return;
  const t = performance.now(); const delta = t - lastFrameTime; lastFrameTime = t;
  if (Math.floor(t / 1000) !== fpsCounter.lastSec) { const fpsElement = document.getElementById('fps'); if (fpsElement) fpsElement.textContent = `${fpsCounter.frames}`; fpsCounter.frames = 0; fpsCounter.lastSec = Math.floor(t / 1000); }
  fpsCounter.frames++;

  // Accumulate fractional speed and run discrete updates accordingly
  speedAccumulator += speedMultiplier;
  let updates = Math.floor(speedAccumulator);
  if (updates > 20) updates = 20; // safety cap to avoid spiral of death if speedMultiplier is very high

  for (let i = 0; i < updates; i++) {
    // AI action in AI_ONLY and AI_DUEL if AI alive
    if ((game.mode === GameMode.AI_ONLY || game.mode === GameMode.AI_DUEL) && game.aiBird && game.aiBird.alive) {
      if (!modelReady || !session) { game.lastAction = 'Waiting model'; }
      else { const state = getAIState(game); const action = await chooseAction(state); if (action === 1) { game.aiBird.jump(); game.lastAction = 'Jump'; } else { game.lastAction = 'Wait'; } }
    }
    game.update();
    if (game.game_over) { running = false; episode += 1; showGameOverOverlay(); const btnStart = document.getElementById('btnStart'); if (btnStart) btnStart.textContent = '🔄 Start Again'; break; }
  }
  speedAccumulator -= Math.floor(speedAccumulator);

  updateUI();
  game.draw(false);
  if (running) requestAnimationFrame(step);
}

function setupEventHandlers() {
  const btnStart = document.getElementById('btnStart');
  if (btnStart) {
    btnStart.textContent = modeLabelStart();
    btnStart.addEventListener('click', async () => {
      // lazy-load model for AI modes
      if ((gameMode === GameMode.AI_ONLY || gameMode === GameMode.AI_DUEL) && !modelReady) { await loadModel(); }
      if (!running && !game.game_over) { running = true; game.start(); btnStart.textContent = modeLabelPause(); requestAnimationFrame(step); }
      else if (!running && game.game_over) { reset(); running = true; game.start(); btnStart.textContent = modeLabelPause(); requestAnimationFrame(step); }
      else if (running) { running = false; btnStart.textContent = modeLabelResume(); }
    });
  }
  const btnReset = document.getElementById('btnReset');
  if (btnReset) {
    btnReset.addEventListener('click', () => { running = false; reset(); const btnStart = document.getElementById('btnStart'); if (btnStart) btnStart.textContent = modeLabelStart(); });
  }
  const speedControl = document.getElementById('speed');
  const speedValue = document.getElementById('speedValue');

  const speedPreset025 = document.getElementById('speed025');
  const speedPreset05 = document.getElementById('speed05');
  const speedPreset1 = document.getElementById('speed1');
  const speedPreset2 = document.getElementById('speed2');
  const speedPreset3 = document.getElementById('speed3');
  const speedPreset5 = document.getElementById('speed5');
  if (speedControl && speedValue) {
    speedControl.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      speedMultiplier = isNaN(v) ? 1 : Math.max(parseFloat(speedControl.min || '0.25'), Math.min(v, parseFloat(speedControl.max || '5')));
      speedValue.textContent = `${parseFloat(speedMultiplier.toFixed(2))}x`;
    });
  }

  if (speedPreset025 && speedControl && speedValue) {
    speedPreset025.addEventListener('click', () => {
      const v = 0.25; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    });
  }
  if (speedPreset05 && speedControl && speedValue) {
    speedPreset05.addEventListener('click', () => {
      const v = 0.5; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    });
  }
  if (speedPreset1 && speedControl && speedValue) {
    speedPreset1.addEventListener('click', () => { const v = 1; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`; });
  }
  if (speedPreset2 && speedControl && speedValue) {
    speedPreset2.addEventListener('click', () => { const v = 2; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`; });
  }
  if (speedPreset3 && speedControl && speedValue) {
    speedPreset3.addEventListener('click', () => { const v = 3; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`; });
  }
  if (speedPreset5 && speedControl && speedValue) {
    speedPreset5.addEventListener('click', () => { const v = 5; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`; });
  }

  // Keyboard shortcuts for quick slow-down presets
  window.addEventListener('keydown', (e) => {
    // avoid messing with typing in inputs (though we don't have text inputs now)
    const ae = document.activeElement;
    if (ae && (ae.tagName === 'INPUT' || ae.tagName === 'TEXTAREA' || ae.isContentEditable)) return;
    if (!speedControl || !speedValue) return;
    if (e.code === 'KeyQ') {
      const v = 0.25; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    } else if (e.code === 'KeyW') {
      const v = 0.5; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    }
  });

  // Mode buttons
  const btnModeAIOnly = document.getElementById('modeAIOnly');
  const btnModeAIDuel = document.getElementById('modeAIDuel');
  const btnModePlayerOnly = document.getElementById('modePlayerOnly');
  function refreshModeButtons() {
    if (!btnModeAIOnly || !btnModeAIDuel || !btnModePlayerOnly) return;
    const active = 'btn-primary'; const inactive = 'btn-secondary';
    const sets = [btnModeAIOnly, btnModeAIDuel, btnModePlayerOnly];
    sets.forEach(b => { b.classList.remove(active); b.classList.add(inactive); });
    if (gameMode === GameMode.AI_ONLY) { btnModeAIOnly.classList.add(active); btnModeAIOnly.classList.remove(inactive); }
    else if (gameMode === GameMode.AI_DUEL) { btnModeAIDuel.classList.add(active); btnModeAIDuel.classList.remove(inactive); }
    else { btnModePlayerOnly.classList.add(active); btnModePlayerOnly.classList.remove(inactive); }
    const btnStart = document.getElementById('btnStart'); if (btnStart) btnStart.textContent = modeLabelStart();
  }
  if (btnModeAIOnly && btnModeAIDuel && btnModePlayerOnly) {
    btnModeAIOnly.addEventListener('click', async () => { if (gameMode === GameMode.AI_ONLY) return; running = false; gameMode = GameMode.AI_ONLY; if (!modelReady) await loadModel(); reset(); refreshModeButtons(); });
    btnModeAIDuel.addEventListener('click', async () => { if (gameMode === GameMode.AI_DUEL) return; running = false; gameMode = GameMode.AI_DUEL; if (!modelReady) await loadModel(); reset(); refreshModeButtons(); });
    btnModePlayerOnly.addEventListener('click', () => { if (gameMode === GameMode.PLAYER_ONLY) return; running = false; gameMode = GameMode.PLAYER_ONLY; reset(); refreshModeButtons(); });
    refreshModeButtons();
  }

  // Player input (keyboard + mouse/touch)
  function playerJump() { if (!game.playerBird || !game.playerBird.alive) return; game.playerBird.jump(); }
  document.addEventListener('keydown', (e) => {
    if (e.code === 'Space' || e.code === 'ArrowUp') {
      e.preventDefault();
      if (gameMode === GameMode.PLAYER_ONLY || gameMode === GameMode.AI_DUEL) {
        game.playerBird.jump();
      }
    } else if (e.code === 'KeyQ') {
      const v = 0.25; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    } else if (e.code === 'KeyW') {
      const v = 0.5; speedControl.value = v; speedMultiplier = v; speedValue.textContent = `${parseFloat(v.toFixed(2))}x`;
    }
  });



  // Player input (keyboard + mouse/touch)
  function playerJump() { if (!game.playerBird || !game.playerBird.alive) return; game.playerBird.jump(); }
  window.addEventListener('keydown', (e) => { if (e.code === 'Space' || e.code === 'ArrowUp') { e.preventDefault(); playerJump(); } });
  const gameCanvas = document.getElementById('game'); if (gameCanvas) { gameCanvas.addEventListener('mousedown', playerJump); gameCanvas.addEventListener('touchstart', (e) => { e.preventDefault(); playerJump(); }, { passive: false }); }
}

function initCanvas() {
  canvas = document.getElementById('game'); canvas.width = SCREEN_WIDTH; canvas.height = SCREEN_HEIGHT; ctx = canvas.getContext('2d'); game.draw(false); updateUI();
}

// Modal functionality
function setupModalHandlers() {
  const readmeBtn = document.getElementById('readmeBtn');
  const modal = document.getElementById('readmeModal');
  const closeModal = document.getElementById('closeModal');

  if (readmeBtn && modal && closeModal) {
    // Open modal with smooth animation
    readmeBtn.addEventListener('click', () => {
      modal.style.display = 'flex';
      document.body.style.overflow = 'hidden'; // Prevent background scrolling
      
      // Force reflow to ensure display change is applied
      modal.offsetHeight;
      
      // Add show class for smooth transition
      requestAnimationFrame(() => {
        modal.classList.add('show');
      });
    });

    // Close modal with smooth animation
    const closeModalFunction = () => {
      modal.classList.remove('show');
      
      // Wait for transition to complete before hiding
      setTimeout(() => {
        if (!modal.classList.contains('show')) {
          modal.style.display = 'none';
          document.body.style.overflow = ''; // Restore scrolling
        }
      }, 400); // Match the CSS transition duration
    };

    // Close modal
    closeModal.addEventListener('click', closeModalFunction);

    // Close modal when clicking outside
    modal.addEventListener('click', (e) => {
      if (e.target === modal) {
        closeModalFunction();
      }
    });

    // Close modal with Escape key
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal.classList.contains('show')) {
        closeModalFunction();
      }
    });
  }
}

window.addEventListener('load', async () => {
  loadBirdImages(); // Load both bird sprites
  initCanvas();
  setupEventHandlers();
  setupModalHandlers();
  // Eagerly load the ONNX model so the status advances past "Initializing Neural Network..."
  try {
    if (!modelReady) {
      await loadModel();
    }
  } catch (e) {
    console.error(e);
  }
});