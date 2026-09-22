import pygame
import random
import sys
import math

# Game constants (physics unchanged - keep in sync with web_models/app.js)
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 600
GRAVITY = 0.25
BIRD_JUMP = -5
PIPE_SPEED = 3
BASE_PIPE_GAP = 150
MIN_PIPE_GAP = 120
MAX_PIPE_GAP = 180
PIPE_WIDTH = 50
BIRD_RADIUS = 15

# Infinite map generation constants
MIN_PIPE_SPACING = 200
MAX_PIPE_SPACING = 350
BASE_PIPE_INTERVAL = 80  # Base frames between pipes
DIFFICULTY_INCREASE_RATE = 0.02  # How fast difficulty increases

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
GREEN = (0, 255, 0)
RED = (255, 0, 0)

# --- polished theme (visual only) ---
SKY_TOP = (96, 165, 250)
SKY_BOTTOM = (224, 242, 254)
CLOUD_COLOR = (255, 255, 255)
HILL_COLOR = (167, 243, 208)
HILL_DARK = (110, 231, 183)
GROUND_TOP = (253, 224, 71)
GROUND_BOTTOM = (202, 138, 4)
GROUND_LINE = (120, 53, 15)
PIPE_BODY = (34, 197, 94)
PIPE_DARK = (21, 128, 61)
PIPE_LIGHT = (134, 239, 172)
PIPE_OUTLINE = (20, 83, 45)
BIRD_BODY = (253, 224, 71)
BIRD_BELLY = (254, 240, 138)
BIRD_OUTLINE = (120, 53, 15)
BIRD_WING = (249, 115, 22)
BIRD_BEAK = (249, 115, 22)


class Bird:
    def __init__(self):
        self.x = 100
        self.y = SCREEN_HEIGHT // 2
        self.velocity = 0
        self.alive = True
        self.radius = BIRD_RADIUS

    def jump(self):
        """Make the bird jump by setting upward velocity"""
        self.velocity = BIRD_JUMP

    def update(self):
        """Update bird position and velocity"""
        self.velocity += GRAVITY
        self.y += self.velocity

    def draw(self, screen, frame=0):
        """Draw a nicer bird: body, belly, wing, eye, beak. Rotates slightly."""
        x, y, r = int(self.x), int(self.y), self.radius
        angle = max(-25, min(25, self.velocity * 4))

        # soft shadow
        shadow = pygame.Surface((r * 2 + 12, r * 2 + 12), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 40), shadow.get_rect())
        screen.blit(shadow, (x - r - 6, y - r - 2))

        body = pygame.Surface((r * 2 + 8, r * 2 + 8), pygame.SRCALPHA)
        cx = cy = r + 4
        # body
        pygame.draw.circle(body, BIRD_OUTLINE, (cx, cy), r + 2)
        pygame.draw.circle(body, BIRD_BODY, (cx, cy), r)
        pygame.draw.circle(body, BIRD_BELLY, (cx - 3, cy + 5), r - 6)
        # highlight
        pygame.draw.circle(body, (255, 255, 255, 160), (cx - 5, cy - 6), 4)
        # wing (flaps)
        flap = math.sin(frame * 0.35) * 4
        wing_y = cy + 2 + flap
        pygame.draw.ellipse(body, BIRD_OUTLINE, (cx - r - 2, wing_y - 6, r + 4, 12))
        pygame.draw.ellipse(body, BIRD_WING, (cx - r, wing_y - 5, r + 2, 10))
        # eye
        pygame.draw.circle(body, WHITE, (cx + 6, cy - 6), 6)
        pygame.draw.circle(body, BIRD_OUTLINE, (cx + 6, cy - 6), 6, 1)
        pygame.draw.circle(body, BLACK, (cx + 8, cy - 6), 3)
        pygame.draw.circle(body, WHITE, (cx + 9, cy - 7), 1)
        # beak
        pygame.draw.polygon(body, BIRD_OUTLINE,
                            [(cx + 10, cy + 1), (cx + 19, cy + 4), (cx + 10, cy + 7)])
        pygame.draw.polygon(body, BIRD_BEAK,
                            [(cx + 10, cy + 2), (cx + 17, cy + 4), (cx + 10, cy + 6)])

        rotated = pygame.transform.rotate(body, -angle)
        screen.blit(rotated, rotated.get_rect(center=(x, y)))

    def get_rect(self):
        """Get bird's collision rectangle"""
        return pygame.Rect(self.x - self.radius, self.y - self.radius,
                           self.radius * 2, self.radius * 2)


class Pipe:
    def __init__(self, gap_size=None, height=None):
        self.x = SCREEN_WIDTH
        self.width = PIPE_WIDTH

        # Dynamic gap size
        if gap_size is None:
            self.gap_size = random.randint(MIN_PIPE_GAP, MAX_PIPE_GAP)
        else:
            self.gap_size = gap_size

        # Dynamic height with more variation
        if height is None:
            min_height = 80
            max_height = int(SCREEN_HEIGHT - self.gap_size - 80)
            # Ensure max_height is greater than min_height
            if max_height <= min_height:
                max_height = min_height + 50
            self.height = random.randint(min_height, max_height)
        else:
            self.height = height

        self.passed = False

    def update(self):
        """Move the pipe to the left"""
        self.x -= PIPE_SPEED

    def _draw_single(self, screen, rect):
        x, y, w, h = rect
        if h <= 0 or w <= 0:
            return
        pygame.draw.rect(screen, PIPE_OUTLINE, (x, y, w, h), border_radius=4)
        inner = pygame.Rect(x + 2, y + 2, w - 4, h - 4)
        # vertical gradient via horizontal bands
        top_c = PIPE_LIGHT
        bot_c = PIPE_BODY
        steps = max(1, inner.width)
        for i in range(steps):
            t = i / max(1, steps - 1)
            c = (
                int(top_c[0] + (bot_c[0] - top_c[0]) * t),
                int(top_c[1] + (bot_c[1] - top_c[1]) * t),
                int(top_c[2] + (bot_c[2] - top_c[2]) * t),
            )
            pygame.draw.line(screen, c,
                             (inner.x + i, inner.y),
                             (inner.x + i, inner.y + inner.height))
        # left highlight
        pygame.draw.line(screen, (255, 255, 255, 180),
                         (x + 6, y + 4), (x + 6, y + h - 4), 3)
        # right shadow
        pygame.draw.line(screen, PIPE_DARK, (x + w - 6, y + 4), (x + w - 6, y + h - 4), 3)

    def draw(self, screen):
        """Draw both top and bottom pipes with caps"""
        # top pipe
        self._draw_single(screen, (self.x, -4, self.width, self.height + 4))
        # top cap
        cap_h, cap_w = 22, self.width + 12
        self._draw_single(screen, (self.x - 6, self.height - cap_h, cap_w, cap_h))
        # bottom pipe
        by = self.height + self.gap_size
        self._draw_single(screen, (self.x, by, self.width, SCREEN_HEIGHT - by + 4))
        # bottom cap
        self._draw_single(screen, (self.x - 6, by, cap_w, cap_h))

    def collide(self, bird):
        """Check if bird collides with this pipe"""
        bird_rect = bird.get_rect()

        # Top pipe collision
        top_pipe_rect = pygame.Rect(self.x, 0, self.width, self.height)
        if bird_rect.colliderect(top_pipe_rect):
            return True

        # Bottom pipe collision
        bottom_pipe_rect = pygame.Rect(self.x, self.height + self.gap_size,
                                       self.width, SCREEN_HEIGHT - (self.height + self.gap_size))
        if bird_rect.colliderect(bottom_pipe_rect):
            return True

        return False

    def is_off_screen(self):
        """Check if pipe is completely off screen"""
        return self.x + self.width < 0


class InfiniteMapGenerator:
    """Handles infinite map generation with dynamic difficulty and varied pipe configurations"""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset the map generator"""
        self.pipe_timer = 0
        self.next_pipe_interval = BASE_PIPE_INTERVAL
        self.total_pipes_generated = 0
        self.difficulty_factor = 1.0
        self.last_pipe_x = SCREEN_WIDTH

    def update(self, pipes, score):
        """Update map generation logic"""
        self.pipe_timer += 1

        # Calculate dynamic difficulty based on score
        self.difficulty_factor = 1.0 + (score * DIFFICULTY_INCREASE_RATE)

        # Check if it's time to generate a new pipe
        if self.pipe_timer >= self.next_pipe_interval:
            self.generate_pipe(pipes)
            self.pipe_timer = 0
            self.total_pipes_generated += 1

    def generate_pipe(self, pipes):
        """Generate a new pipe with dynamic properties"""
        # Calculate dynamic spacing based on difficulty
        base_spacing = random.randint(MIN_PIPE_SPACING, MAX_PIPE_SPACING)
        difficulty_spacing_reduction = min(50, self.difficulty_factor * 10)
        actual_spacing = max(MIN_PIPE_SPACING, base_spacing - difficulty_spacing_reduction)

        # Ensure proper spacing from last pipe
        if pipes:
            last_pipe = pipes[-1]
            target_x = max(last_pipe.x + actual_spacing, SCREEN_WIDTH)
        else:
            target_x = SCREEN_WIDTH

        # Create pipe with dynamic properties
        pipe = self.create_dynamic_pipe()
        pipe.x = target_x
        pipes.append(pipe)

        # Calculate next pipe interval with some randomness
        base_interval = max(30, BASE_PIPE_INTERVAL - (self.difficulty_factor * 5))
        self.next_pipe_interval = random.randint(int(base_interval * 0.8), int(base_interval * 1.2))

    def create_dynamic_pipe(self):
        """Create a pipe with dynamic properties based on current difficulty"""
        # Dynamic gap size - gets smaller with difficulty
        gap_reduction = min(30, self.difficulty_factor * 3)
        gap_size = max(MIN_PIPE_GAP, BASE_PIPE_GAP - gap_reduction)
        gap_size += random.randint(-10, 10)  # Add some randomness

        # Create different pipe patterns based on total pipes generated
        pattern_type = self.total_pipes_generated % 5

        if pattern_type == 0:  # Normal pipe
            return Pipe(gap_size=gap_size)
        elif pattern_type == 1:  # High pipe
            height = random.randint(50, 120)
            return Pipe(gap_size=gap_size, height=height)
        elif pattern_type == 2:  # Low pipe
            min_height = int(SCREEN_HEIGHT - gap_size - 120)
            max_height = int(SCREEN_HEIGHT - gap_size - 50)
            if min_height >= max_height:
                min_height = max_height - 20
            height = random.randint(min_height, max_height)
            return Pipe(gap_size=gap_size, height=height)
        elif pattern_type == 3:  # Medium-high pipe
            height = random.randint(120, 200)
            return Pipe(gap_size=gap_size, height=height)
        else:  # Medium-low pipe
            min_height = int(SCREEN_HEIGHT - gap_size - 200)
            max_height = int(SCREEN_HEIGHT - gap_size - 120)
            if min_height >= max_height:
                min_height = max_height - 20
            height = random.randint(min_height, max_height)
            return Pipe(gap_size=gap_size, height=height)


class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Flappy Bird AI")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 34, bold=True)
        self.small_font = pygame.font.SysFont("arial", 20)
        self.tiny_font = pygame.font.SysFont("arial", 16)
        self.map_generator = InfiniteMapGenerator()
        self.frame = 0
        self.clouds = [
            {"x": random.randint(0, SCREEN_WIDTH), "y": random.randint(40, 220),
             "s": random.uniform(0.6, 1.2), "v": random.uniform(0.2, 0.6)}
            for _ in range(5)
        ]
        self.ground_offset = 0
        self.reset_game()

    def reset_game(self):
        """Reset game state for a new game"""
        self.bird = Bird()
        self.pipes = []
        self.score = 0
        self.game_over = False
        self.map_generator.reset()

        # Generate initial pipes for smooth start
        self.generate_initial_pipes()

    def generate_initial_pipes(self):
        """Generate initial pipes to ensure smooth gameplay start"""
        for i in range(3):
            pipe = Pipe()
            pipe.x = SCREEN_WIDTH + (i * 250)
            self.pipes.append(pipe)

    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    if not self.game_over:
                        self.bird.jump()
                    else:
                        self.reset_game()
                elif event.key == pygame.K_ESCAPE:
                    return False
        return True

    def update_game(self):
        """Update game logic"""
        self.frame += 1
        for c in self.clouds:
            c["x"] -= c["v"]
            if c["x"] < -90:
                c["x"] = SCREEN_WIDTH + 60
                c["y"] = random.randint(30, 230)
        self.ground_offset = (self.ground_offset + PIPE_SPEED) % 24

        if self.game_over:
            return

        # Update bird
        self.bird.update()

        # Update infinite map generation
        self.map_generator.update(self.pipes, self.score)

        # Update pipes
        for pipe in self.pipes[:]:  # Use slice copy to safely modify list
            pipe.update()

            # Check collision
            if pipe.collide(self.bird):
                self.bird.alive = False
                self.game_over = True

            # Check if bird passed pipe
            if pipe.x + pipe.width < self.bird.x and not pipe.passed:
                pipe.passed = True
                self.score += 1

            # Remove off-screen pipes
            if pipe.is_off_screen():
                self.pipes.remove(pipe)

        # Check boundaries (leave room for ground strip)
        if self.bird.y < 0 or self.bird.y > SCREEN_HEIGHT - 46:
            self.bird.alive = False
            self.game_over = True

    def draw(self):
        """Draw everything on screen"""
        self.draw_background()

        # Draw pipes
        for pipe in self.pipes:
            pipe.draw(self.screen)

        self.draw_ground()

        # Draw bird
        if self.bird.alive:
            self.bird.draw(self.screen, self.frame)
        else:
            # Draw dead bird tilted
            self.bird.draw(self.screen, self.frame)

        # Draw UI
        self.draw_ui()

        pygame.display.flip()

    def draw_background(self):
        """Sky gradient + clouds + distant hills"""
        for y in range(SCREEN_HEIGHT):
            t = y / SCREEN_HEIGHT
            r = int(SKY_TOP[0] + (SKY_BOTTOM[0] - SKY_TOP[0]) * t)
            g = int(SKY_TOP[1] + (SKY_BOTTOM[1] - SKY_TOP[1]) * t)
            b = int(SKY_TOP[2] + (SKY_BOTTOM[2] - SKY_TOP[2]) * t)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))

        # sun
        pygame.draw.circle(self.screen, (255, 249, 196), (330, 80), 30)
        pygame.draw.circle(self.screen, (254, 240, 138), (330, 80), 24)

        # clouds
        for c in self.clouds:
            x, y, s = int(c["x"]), int(c["y"]), c["s"]
            for dx, dy, rad in [(0, 0, 20), (-22, 6, 14), (22, 6, 15), (0, -8, 14)]:
                pygame.draw.circle(self.screen, CLOUD_COLOR,
                                   (int(x + dx * s), int(y + dy * s)), int(rad * s))
        # hills
        pygame.draw.ellipse(self.screen, HILL_COLOR, (-80, 470, 260, 120))
        pygame.draw.ellipse(self.screen, HILL_DARK, (200, 480, 280, 120))

    def draw_ground(self):
        gh = 46
        y0 = SCREEN_HEIGHT - gh
        for y in range(y0, SCREEN_HEIGHT):
            t = (y - y0) / gh
            r = int(GROUND_TOP[0] + (GROUND_BOTTOM[0] - GROUND_TOP[0]) * t)
            g = int(GROUND_TOP[1] + (GROUND_BOTTOM[1] - GROUND_TOP[1]) * t)
            b = int(GROUND_TOP[2] + (GROUND_BOTTOM[2] - GROUND_TOP[2]) * t)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))
        pygame.draw.line(self.screen, GROUND_LINE, (0, y0), (SCREEN_WIDTH, y0), 3)
        for x in range(-24, SCREEN_WIDTH + 24, 24):
            xx = x - self.ground_offset
            pygame.draw.line(self.screen, GROUND_LINE, (xx, y0 + 8), (xx + 12, y0 + 8), 2)

    def _text(self, msg, font, color, pos, center=False, shadow=True):
        if shadow:
            img = font.render(msg, True, (15, 23, 42))
            rect = img.get_rect(center=pos) if center else img.get_rect(topleft=(pos[0] + 2, pos[1] + 2))
            self.screen.blit(img, rect)
        img = font.render(msg, True, color)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)
        return rect

    def draw_ui(self):
        """Score pill, difficulty, game over panel, hints"""
        # score pill
        pill_w, pill_h = 150, 44
        pill = pygame.Surface((pill_w, pill_h), pygame.SRCALPHA)
        pygame.draw.rect(pill, (15, 23, 42, 170), pill.get_rect(), border_radius=22)
        pygame.draw.rect(pill, (255, 255, 255, 90), pill.get_rect(), 2, border_radius=22)
        self.screen.blit(pill, (12, 12))
        self._text(f"Score  {self.score}", self.small_font, WHITE, (28, 24), shadow=False)

        diff = f"{self.map_generator.difficulty_factor:.1f}x"
        self._text(f"level {diff}", self.tiny_font, (224, 242, 254), (SCREEN_WIDTH - 76, 26))

        # Draw game over message
        if self.game_over:
            panel = pygame.Surface((320, 130), pygame.SRCALPHA)
            pygame.draw.rect(panel, (15, 23, 42, 210), panel.get_rect(), border_radius=16)
            pygame.draw.rect(panel, (255, 255, 255, 60), panel.get_rect(), 2, border_radius=16)
            self.screen.blit(panel, (40, SCREEN_HEIGHT // 2 - 80))
            self._text("GAME OVER", self.font, (253, 224, 71),
                       (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 52), center=True)
            self._text(f"score: {self.score}", self.small_font, WHITE,
                       (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 12), center=True)
            self._text("SPACE = restart   ESC = quit", self.tiny_font, (203, 213, 225),
                       (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 18), center=True)

        # Draw instructions
        if self.score == 0 and not self.game_over and self.frame < 600:
            self._text("SPACE = flap", self.small_font, WHITE,
                       (SCREEN_WIDTH // 2, SCREEN_HEIGHT - 90), center=True)

    def run(self):
        """Main game loop"""
        running = True
        while running:
            running = self.handle_events()
            self.update_game()
            self.draw()
            self.clock.tick(60)  # 60 FPS

        pygame.quit()
        sys.exit()


def main():
    """Main function to start the game"""
    game = Game()
    game.run()


if __name__ == "__main__":
    main()
