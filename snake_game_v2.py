import cv2
import numpy as np
import random
import time


import mediapipe as mp

# Initialiser Hands avec la syntaxe correcte pour cette version
mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_drawing = mp.solutions.drawing_utils

# Paramètres du jeu
GRID_SIZE = 20
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
GAME_SPEED = 0.1  # Délai entre chaque mouvement (secondes)

# Classes de couleurs
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (0, 0, 255)
GREEN = (0, 255, 0)
LIGHT_GREEN = (100, 255, 100)
CYAN = (255, 255, 0)

class Snake:
    def __init__(self):
        self.body = [(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)]
        self.direction = (GRID_SIZE, 0)
        self.next_direction = (GRID_SIZE, 0)
        self.grow_pending = False
        
    def update(self):
        self.direction = self.next_direction
        head_x, head_y = self.body[0]
        new_head = (head_x + self.direction[0], head_y + self.direction[1])
        
        # Vérifier les collisions avec les murs
        if (new_head[0] < 0 or new_head[0] >= SCREEN_WIDTH or
            new_head[1] < 0 or new_head[1] >= SCREEN_HEIGHT):
            return False  # Collision avec mur
        
        # Vérifier les collisions avec le corps
        if new_head in self.body:
            return False  # Collision avec soi-même
        
        self.body.insert(0, new_head)
        
        if not self.grow_pending:
            self.body.pop()
        else:
            self.grow_pending = False
        
        return True
    
    def grow(self):
        self.grow_pending = True
    
    def set_direction(self, new_direction):
        # Empêcher le snake de faire demi-tour
        if (new_direction[0] * -1, new_direction[1] * -1) != self.direction:
            self.next_direction = new_direction
    
    def draw(self, frame):
        # Dessiner le corps
        for segment in self.body[1:]:
            cv2.rectangle(frame, (segment[0], segment[1]), 
                         (segment[0] + GRID_SIZE, segment[1] + GRID_SIZE), 
                         GREEN, -1)
            cv2.rectangle(frame, (segment[0], segment[1]), 
                         (segment[0] + GRID_SIZE, segment[1] + GRID_SIZE), 
                         LIGHT_GREEN, 2)
        
        # Dessiner la tête (en rouge)
        head = self.body[0]
        cv2.rectangle(frame, (head[0], head[1]), 
                     (head[0] + GRID_SIZE, head[1] + GRID_SIZE), 
                     RED, -1)
        cv2.rectangle(frame, (head[0], head[1]), 
                     (head[0] + GRID_SIZE, head[1] + GRID_SIZE), 
                     WHITE, 2)

class Game:
    def __init__(self):
        self.snake = Snake()
        self.food = self.spawn_food()
        self.score = 0
        self.start_time = time.time()
        self.elapsed_time = 0
        
    def spawn_food(self):
        while True:
            food = (random.randint(0, (SCREEN_WIDTH - GRID_SIZE) // GRID_SIZE) * GRID_SIZE,
                   random.randint(0, (SCREEN_HEIGHT - GRID_SIZE) // GRID_SIZE) * GRID_SIZE)
            if food not in self.snake.body:
                return food
    
    def update(self):
        if not self.snake.update():
            return False  # Jeu terminé
        
        # Vérifier si le snake mange la nourriture
        if self.snake.body[0] == self.food:
            self.snake.grow()
            self.score += 10
            self.food = self.spawn_food()
        
        self.elapsed_time = int(time.time() - self.start_time)
        return True
    
    def draw(self, frame):
        # Grille de fond
        for x in range(0, SCREEN_WIDTH, GRID_SIZE):
            cv2.line(frame, (x, 0), (x, SCREEN_HEIGHT), (50, 50, 50), 1)
        for y in range(0, SCREEN_HEIGHT, GRID_SIZE):
            cv2.line(frame, (0, y), (SCREEN_WIDTH, y), (50, 50, 50), 1)
        
        # Dessiner le snake
        self.snake.draw(frame)
        
        # Dessiner la nourriture (cyan)
        cv2.rectangle(frame, 
                     (self.food[0], self.food[1]),
                     (self.food[0] + GRID_SIZE, self.food[1] + GRID_SIZE),
                     CYAN, -1)
        cv2.circle(frame,
                  (self.food[0] + GRID_SIZE // 2, self.food[1] + GRID_SIZE // 2),
                  GRID_SIZE // 2 - 2, WHITE, 2)

def get_hand_direction(hand_landmarks, frame_width, frame_height):
    """
    Déterminer la direction du snake basée sur la position de la main
    """
    if not hand_landmarks:
        return None
    
    # Utiliser le poignet (index 0)
    wrist = hand_landmarks.landmark[0]
    wrist_pos = (wrist.x * frame_width, wrist.y * frame_height)
    
    # Déterminer la zone de la main
    center_x = frame_width / 2
    center_y = frame_height / 2
    
    dx = wrist_pos[0] - center_x
    dy = wrist_pos[1] - center_y
    
    abs_dx = abs(dx)
    abs_dy = abs(dy)
    
    # Seuil pour éviter les mouvements accidentels
    threshold = 50
    
    if abs_dx > abs_dy and abs_dx > threshold:
        return (GRID_SIZE, 0) if dx > 0 else (-GRID_SIZE, 0)
    elif abs_dy > threshold:
        return (0, GRID_SIZE) if dy > 0 else (0, -GRID_SIZE)
    
    return None

def draw_ui(frame, game, hand_detected):
    """Dessiner l'interface utilisateur"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    
    # Score
    cv2.putText(frame, f"Score: {game.score}", (10, 30),
                font, font_scale, WHITE, thickness)
    
    # Temps
    cv2.putText(frame, f"Temps: {game.elapsed_time}s", (10, 65),
                font, font_scale, WHITE, thickness)
    
    # Longueur du snake
    cv2.putText(frame, f"Longueur: {len(game.snake.body)}", (10, 100),
                font, font_scale, WHITE, thickness)
    
    # État détection main
    status_color = GREEN if hand_detected else (100, 100, 100)
    status_text = "Main détectée ✓" if hand_detected else "Main non détectée"
    cv2.putText(frame, status_text, (SCREEN_WIDTH - 250, 30),
                font, font_scale, status_color, thickness)
    
    # Instructions
    cv2.putText(frame, "Bougez votre main pour contrôler | Q: Quitter",
                (10, SCREEN_HEIGHT - 10), font, 0.5, (150, 150, 150), 1)

# Ouvrir la caméra
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit()

# Initialiser le jeu
game = Game()
last_move_time = time.time()
game_over = False



while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Redimensionner le cadre de la caméra pour correspondre à la taille du jeu
    frame = cv2.resize(frame, (SCREEN_WIDTH, SCREEN_HEIGHT))
    
    # Convertir en RGB pour MediaPipe
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_hands.process(frame_rgb)
    
    hand_detected = False
    
    # Traiter les landmarks de la main
    if results.multi_hand_landmarks and not game_over:
        hand_landmarks = results.multi_hand_landmarks[0]
        hand_detected = True
        
        # Obtenir la direction basée sur la position de la main
        direction = get_hand_direction(hand_landmarks, SCREEN_WIDTH, SCREEN_HEIGHT)
        if direction:
            game.snake.set_direction(direction)
        
        # Dessiner la main
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS,
                                 mp_drawing.DrawingSpec(color=LIGHT_GREEN, thickness=2),
                                 mp_drawing.DrawingSpec(color=CYAN, thickness=2))
    
    # Mettre à jour le jeu
    current_time = time.time()
    if current_time - last_move_time > GAME_SPEED and not game_over:
        if not game.update():
            game_over = True
            print(f" Game Over! Score final: {game.score}")
        last_move_time = current_time
    
    # Dessiner le jeu
    game.draw(frame)
    
    # Dessiner l'UI
    draw_ui(frame, game, hand_detected)
    
    # Afficher le message de game over
    if game_over:
        overlay = frame.copy()
        cv2.rectangle(overlay, (SCREEN_WIDTH // 4, SCREEN_HEIGHT // 3),
                     (3 * SCREEN_WIDTH // 4, 2 * SCREEN_HEIGHT // 3),
                     BLACK, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "GAME OVER", (SCREEN_WIDTH // 2 - 120, SCREEN_HEIGHT // 2 - 40),
                   font, 1.5, RED, 3)
        cv2.putText(frame, f"Score: {game.score}", (SCREEN_WIDTH // 2 - 80, SCREEN_HEIGHT // 2 + 20),
                   font, 1, WHITE, 2)
        cv2.putText(frame, "Appuyez sur R pour recommencer", (SCREEN_WIDTH // 2 - 150, SCREEN_HEIGHT // 2 + 70),
                   font, 0.7, WHITE, 2)
    
    # Afficher le frame
    cv2.imshow("Snake Game - Contrôle à la main", frame)
    
    # Gestion des touches
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("👋 Jeu terminé, à bientôt!")
        break
    elif key == ord('r') and game_over:
        game = Game()
        game_over = False
        last_move_time = time.time()
        print("🔄 Nouveau jeu commencé!")

cap.release()
cv2.destroyAllWindows()
mp_hands.close()

