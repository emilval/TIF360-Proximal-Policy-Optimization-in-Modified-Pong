import pygame
import random
import numpy as np


WIDTH = 1000
HEIGHT = 600
FPS = 60

BG = (0, 0, 0)
FG = (245, 245, 245)

BORDER = 8

PADDLE_W = 12
PADDLE_H = 80
PADDLE_MARGIN = 18
PADDLE_SPEED = 6

BALL_SIZE = 12
BALL_SPEED_X = 6
BALL_SPEED_Y = 4

LEFT_X = PADDLE_MARGIN
RIGHT_X = WIDTH - PADDLE_MARGIN - PADDLE_W

DASH_H = 14
DASH_GAP = 10


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Paddle:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.target_y = y

    @property
    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), PADDLE_W, PADDLE_H)

    @property
    def center_y(self):
        return self.y + PADDLE_H / 2

    def update(self):
        dy = self.target_y - self.center_y

        if abs(dy) < PADDLE_SPEED:
            self.y += dy
        else:
            self.y += PADDLE_SPEED if dy > 0 else -PADDLE_SPEED

        self.y = clamp(self.y, BORDER, HEIGHT - BORDER - PADDLE_H)


class Ball:
    def __init__(self):
        self.reset()

    @property
    def rect(self):
        return pygame.Rect(int(self.x), int(self.y), BALL_SIZE, BALL_SIZE)

    @property
    def center_y(self):
        return self.y + BALL_SIZE / 2

    def reset(self):
        self.x = WIDTH / 2
        self.y = random.uniform(HEIGHT * 0.2, HEIGHT * 0.8)

        self.vx = abs(BALL_SPEED_X)

        vy = random.uniform(-BALL_SPEED_Y, BALL_SPEED_Y)
        if abs(vy) < 1.5:
            vy = 1.5 if vy >= 0 else -1.5
        self.vy = vy

    def update(self):
        self.x += self.vx
        self.y += self.vy

        if self.y <= BORDER or self.y >= HEIGHT - BORDER:
            self.vy *= -1


def unbeatable_ai(paddle, ball):
    if ball.vx < 0:
        paddle.target_y = ball.center_y
    else:
        paddle.target_y = HEIGHT / 2

def random_agent_action():
    return random.uniform(BORDER, HEIGHT - BORDER)

class PongGame:

    def __init__(self):
        self.left  = Paddle(LEFT_X,  HEIGHT / 2)
        self.right = Paddle(RIGHT_X, HEIGHT / 2)
        self.ball  = Ball()
        self.left_score  = 0
        self.right_score = 0
        self._first_phase = True
        self._prev_right_score = 0
        self.ball_last_y = 0

    def _tick(self, action):
        unbeatable_ai(self.left, self.ball)
        self.left.update()
        self.right.update()
        self.ball.update()

        if self.ball.rect.colliderect(self.left.rect):
            self.ball.vx = abs(self.ball.vx)

        hit_right = False
        if self.ball.rect.colliderect(self.right.rect):
            self.ball.vx = -abs(self.ball.vx)
            self._first_phase = False
            hit_right = True

        scored = None
        if self.ball.x < 0:
            self.right_score += 1
            scored = "right"
            self.ball_last_y = self.ball.y
            self.ball.reset()
            self._first_phase = True
        elif self.ball.x > WIDTH:
            self.left_score += 1
            scored = "left"
            self.ball_last_y = self.ball.y
            self.ball.reset()
            self._first_phase = True

        obs = self._obs()
        return scored, hit_right, obs


    def step(self, action: float):
        self.right.target_y = clamp(
            action,
            BORDER,
            HEIGHT - BORDER - PADDLE_H
        )

        while True:
            scored, hit_right, obs = self._tick(action)

            if scored is not None:

                if scored == "left":
                    proximity = 1.0 - abs(
                        self.right.center_y - self.ball_last_y
                    ) / HEIGHT

                    reward = proximity - 1
                else:
                    reward = 0.0

                return obs, reward, True

            if hit_right:
                position_error = abs(
                    self.right.center_y - self.ball.center_y
                ) / HEIGHT

                proximity = 1.0 - abs(
                    self.right.center_y - self.ball_last_y
                ) / HEIGHT

                reward = proximity - 0.8
                return obs, reward, False

    def reset(self, stage=1):
        self.left = Paddle(LEFT_X, HEIGHT / 2)
        self.right = Paddle(RIGHT_X, HEIGHT / 2)
        self.left_score = 0
        self.right_score = 0

        if stage == 1:
            self.ball.x = WIDTH * 0.75
            self.ball.y = random.uniform(HEIGHT * 0.2, HEIGHT * 0.8)
            self.ball.vx = abs(BALL_SPEED_X)
            self.ball.vy = 0
        elif stage == 2:
            self.ball.x = WIDTH * 0.6
            self.ball.y = random.uniform(HEIGHT * 0.2, HEIGHT * 0.8)
            self.ball.vx = abs(BALL_SPEED_X)
            self.ball.vy = random.uniform(-BALL_SPEED_Y * 0.5, BALL_SPEED_Y * 0.5)
        elif stage == 3:
            self.ball.reset()

        self._first_phase = True
        while self._first_phase:
            self.right.y = clamp(
                self.ball.center_y - PADDLE_H / 2,
                BORDER, HEIGHT - BORDER - PADDLE_H
            )
            _, _, obs = self._tick(action=self.right.y)
        _, _, obs = self._tick(action=self.right.y)
        self.right.target_y = self.right.y
        return obs

    def _obs(self):
        return np.array([
            self.left.center_y  / HEIGHT,
            self.right.center_y / HEIGHT,
            self.ball.x         / WIDTH,
            self.ball.y         / HEIGHT,
            self.ball.vx        / BALL_SPEED_X,
            self.ball.vy        / BALL_SPEED_Y,
        ], dtype=np.float32)

    def _reward(self, scored):
        if scored == "left":
            return -1.0


    def _predict_ball_landing(self):
        x, y, vx, vy = self.ball.x, self.ball.y, self.ball.vx, self.ball.vy
        if vx <= 0:

            return self.right.center_y
        while x < RIGHT_X:
            x += vx
            y += vy
            if y <= BORDER or y >= HEIGHT - BORDER:
                vy *= -1
        return clamp(y, BORDER, HEIGHT - BORDER)
