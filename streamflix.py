# ============================================================
# SIRM — Sistema Inteligente de Recomendación de Películas
# ============================================================
# Instalación de dependencias:
#   pip install customtkinter pillow networkx requests
#
# Ejecución:
#   python streamflix.py
# ============================================================

import json, os, threading, io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFont
import networkx as nx

try:
    import requests
except ImportError:
    requests = None

# --- Constantes de diseño ---
BG_DARK = "#141414"
BG_CARD = "#1f1f1f"
BG_HOVER = "#2a2a2a"
RED_BRAND = "#E50914"
RED_DARK = "#B00020"
GREEN_LIKE = "#1DB954"
TEXT_WHITE = "#FFFFFF"
TEXT_GRAY = "#AAAAAA"
TEXT_DIM = "#777777"
FONT_FAMILY = "Segoe UI"

POSTER_W, POSTER_H = 180, 270
POSTER_BIG_W, POSTER_BIG_H = 300, 450
POSTER_SM_W, POSTER_SM_H = 120, 180

BASE_DIR = Path(__file__).resolve().parent
MOVIES_FILE = BASE_DIR / "movies.json"
GRAPH_FILE = BASE_DIR / "graph_data.json"
FIXED_GRAPH_FILE = BASE_DIR / "fixed_graph_data.json"
CACHE_DIR = BASE_DIR / ".poster_cache"
CACHE_DIR.mkdir(exist_ok=True)

USERS = [f"Usuario_{i}" for i in range(1, 6)]

PAGE_SIZE = 24
_download_pool = ThreadPoolExecutor(max_workers=6)


# ============================================================
# DataManager
# ============================================================
class DataManager:
    """Carga/guardado de movies.json y graph_data.json."""

    @staticmethod
    def load_movies() -> List[dict]:
        if not MOVIES_FILE.exists():
            return []
        with open(MOVIES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("movies", [])

    @staticmethod
    def load_graph_data() -> dict:
        if not GRAPH_FILE.exists():
            return {"likes": {}, "dislikes": {}}
        with open(GRAPH_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def save_graph_data(likes: Dict[str, List[str]], dislikes: Dict[str, List[str]]):
        with open(GRAPH_FILE, "w", encoding="utf-8") as f:
            json.dump({"likes": likes, "dislikes": dislikes}, f, indent=2, ensure_ascii=False)

    @staticmethod
    def load_fixed_graph_data() -> dict:
        if not FIXED_GRAPH_FILE.exists():
            return {"likes": {}, "dislikes": {}}
        with open(FIXED_GRAPH_FILE, "r", encoding="utf-8") as f:
            return json.load(f)


# ============================================================
# GraphEngine
# ============================================================
class GraphEngine:
    """Grafo bipartito y sistema de recomendaciones."""

    def __init__(self, movies: List[dict]):
        self.movies = {m["id"]: m for m in movies}
        self.G = nx.Graph()
        self.likes: Dict[str, Set[str]] = {u: set() for u in USERS}
        self.dislikes: Dict[str, Set[str]] = {u: set() for u in USERS}
        # Añadir nodos de películas
        for mid in self.movies:
            self.G.add_node(f"movie_{mid}", bipartite=1)
        for u in USERS:
            self.G.add_node(u, bipartite=0)

    def load_state(self, data: dict, is_community=False):
        likes_dict = data.get("likes", {})
        dislikes_dict = data.get("dislikes", {})
        
        for u, ids in likes_dict.items():
            for mid in ids:
                self.add_like(u, mid, persist=False)
        
        for u, ids in dislikes_dict.items():
            self.dislikes.setdefault(u, set()).update(ids)
            # Para dislikes en la comunidad, también quitamos la arista si existiera
            for mid in ids:
                mn = f"movie_{mid}"
                if self.G.has_edge(u, mn):
                    self.G.remove_edge(u, mn)

    def clear_community_data(self, data: dict):
        """Elimina los usuarios de la comunidad y sus aristas del grafo."""
        comm_users = list(data.get("likes", {}).keys()) + list(data.get("dislikes", {}).keys())
        for u in set(comm_users):
            if self.G.has_node(u) and u not in USERS:
                self.G.remove_node(u)
            if u in self.likes: del self.likes[u]
            if u in self.dislikes: del self.dislikes[u]

    def add_like(self, user: str, movie_id: str, persist=True):
        self.likes.setdefault(user, set()).add(movie_id)
        self.dislikes.setdefault(user, set()).discard(movie_id)
        mn = f"movie_{movie_id}"
        if not self.G.has_node(user):
            self.G.add_node(user, bipartite=0)
        if not self.G.has_node(mn):
            self.G.add_node(mn, bipartite=1)
        self.G.add_edge(user, mn)

    def add_dislike(self, user: str, movie_id: str):
        self.dislikes.setdefault(user, set()).add(movie_id)
        self.likes.setdefault(user, set()).discard(movie_id)
        # Asegurar que no hay arista en el grafo si es un dislike
        mn = f"movie_{movie_id}"
        if self.G.has_edge(user, mn):
            self.G.remove_edge(user, mn)

    def remove_vote(self, user: str, movie_id: str):
        """Elimina cualquier voto (like o dislike) del usuario para esta película."""
        # Quitar de sets
        if user in self.likes and movie_id in self.likes[user]:
            self.likes[user].remove(movie_id)
        if user in self.dislikes and movie_id in self.dislikes[user]:
            self.dislikes[user].remove(movie_id)
        
        # Quitar arista del grafo
        mn = f"movie_{movie_id}"
        if self.G.has_edge(user, mn):
            self.G.remove_edge(user, mn)

    def get_vote(self, user: str, movie_id: str) -> Optional[str]:
        if movie_id in self.likes.get(user, set()):
            return "like"
        if movie_id in self.dislikes.get(user, set()):
            return "dislike"
        return None

    def voted_movies(self, user: str) -> Set[str]:
        return self.likes.get(user, set()) | self.dislikes.get(user, set())

    def get_blocked_movies(self, user: str) -> Set[str]:
        """Retorna el set de películas con dislike (lista negra permanente)."""
        return self.dislikes.get(user, set()).copy()

    def _jaccard_similarity(self, user_a: str, user_b: str) -> float:
        """Calcula el Índice de Jaccard entre dos usuarios basado en sus likes."""
        likes_a = self.likes.get(user_a, set())
        likes_b = self.likes.get(user_b, set())
        if not likes_a and not likes_b:
            return 0.0
        intersection = likes_a & likes_b
        union = likes_a | likes_b
        return len(intersection) / len(union) if union else 0.0

    def recommend_by_like(self, user: str, movie_id: str) -> List[dict]:
        """Recomendaciones basadas en grafo bipartito tras un like.
        
        1. Busca vecinos de la película con arista positiva (otros usuarios con like).
        2. Calcula Jaccard entre usuario activo y cada vecino.
        3. Recopila películas con like de esos vecinos, ponderadas por Jaccard.
        4. Aplica filtro de exclusión permanente (dislike).
        """
        mn = f"movie_{movie_id}"
        voted = self.voted_movies(user)
        blocked = self.get_blocked_movies(user)

        # Vecinos de la película (usuarios que dieron like) excluyendo al activo
        if self.G.has_node(mn):
            likers = [n for n in self.G.neighbors(mn) if n != user]
        else:
            likers = []

        if likers:
            # Ordenar vecinos por Jaccard descendente
            user_jaccard = [(v, self._jaccard_similarity(user, v)) for v in likers]
            user_jaccard.sort(key=lambda x: x[1], reverse=True)

            scores: Dict[str, float] = {}
            for v, jac in user_jaccard:
                weight = jac if jac > 0 else 0.1  # peso mínimo para usuarios sin intersección
                for m_node in self.G.neighbors(v):
                    mid = m_node.replace("movie_", "")
                    if (mid != movie_id and mid in self.movies and mid not in blocked):
                        scores[mid] = scores.get(mid, 0.0) + weight

            if scores:
                ranked = sorted(scores, key=lambda x: scores[x], reverse=True)[:12]
                return [self.movies[mid] for mid in ranked if mid in self.movies]

        return []

    def recommend_by_dislike(self, user: str, movie_id: str) -> List[dict]:
        """Recomendaciones basadas en grafo bipartito tras un dislike.
        
        1. Busca usuarios que también dieron dislike a esa película.
        2. Calcula Jaccard entre usuario activo y cada uno.
        3. Recopila películas con LIKE de esos usuarios.
        4. Aplica filtro de exclusión permanente (dislike).
        """
        voted = self.voted_movies(user)
        blocked = self.get_blocked_movies(user)

        # Buscar usuarios que dieron dislike a la misma película
        dislikers = []
        for u, dset in self.dislikes.items():
            if u != user and movie_id in dset:
                dislikers.append(u)

        if dislikers:
            user_jaccard = [(v, self._jaccard_similarity(user, v)) for v in dislikers]
            user_jaccard.sort(key=lambda x: x[1], reverse=True)

            scores: Dict[str, float] = {}
            for v, jac in user_jaccard:
                weight = jac if jac > 0 else 0.1
                for liked_mid in self.likes.get(v, set()):
                    if (liked_mid != movie_id and liked_mid in self.movies 
                            and liked_mid not in blocked):
                        scores[liked_mid] = scores.get(liked_mid, 0.0) + weight

            if scores:
                ranked = sorted(scores, key=lambda x: scores[x], reverse=True)[:12]
                return [self.movies[mid] for mid in ranked if mid in self.movies]

        return []

    def recommend(self, user: str, movie_id: str) -> List[dict]:
        """Recomendaciones generales con filtro de exclusión por dislike."""
        mn = f"movie_{movie_id}"
        voted = self.voted_movies(user)
        blocked = self.get_blocked_movies(user)

        if self.G.has_node(mn):
            likers = [n for n in self.G.neighbors(mn) if n != user]
        else:
            likers = []

        if likers:
            scores: Dict[str, int] = {}
            for v in likers:
                for m_node in self.G.neighbors(v):
                    mid = m_node.replace("movie_", "")
                    if (mid != movie_id and mid in self.movies and mid not in blocked):
                        scores[mid] = scores.get(mid, 0) + 1
            if scores:
                ranked = sorted(scores, key=lambda x: scores[x], reverse=True)[:6]
                return [self.movies[mid] for mid in ranked if mid in self.movies]

        return []

    def export(self) -> Tuple[dict, dict]:
        likes = {u: sorted(ids) for u, ids in self.likes.items() if ids}
        dislikes = {u: sorted(ids) for u, ids in self.dislikes.items() if ids}
        return likes, dislikes


# ============================================================
# Utilidades de imágenes
# ============================================================
_image_cache: Dict[str, ctk.CTkImage] = {}


def _make_placeholder(w, h, text="", color="#333333"):
    img = Image.new("RGB", (w, h), color)
    d = ImageDraw.Draw(img)
    if text:
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
        bbox = d.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text(((w - tw) // 2, (h - th) // 2), text, fill="#999999", font=font)
    return img


def _download_poster_work(url: str, w: int, h: int, movie_id: str):
    """Descarga póster (ejecutado en thread pool). Retorna CTkImage."""
    cache_path = CACHE_DIR / f"{movie_id}_{w}x{h}.png"
    try:
        if cache_path.exists():
            img = Image.open(cache_path).convert("RGB")
        else:
            if not requests or not url:
                raise ValueError("No URL")
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            img_save = img.resize((w, h), Image.LANCZOS)
            img_save.save(cache_path, "PNG")
        img = img.resize((w, h), Image.LANCZOS)
    except Exception:
        img = _make_placeholder(w, h, "Sin imagen")
    return ctk.CTkImage(light_image=img, dark_image=img, size=(w, h))


def download_poster(url: str, w: int, h: int, movie_id: str, callback):
    """Envía descarga al pool y llama callback con el resultado."""
    def _done(future):
        try:
            callback(future.result())
        except Exception:
            pass
    fut = _download_pool.submit(_download_poster_work, url, w, h, movie_id)
    fut.add_done_callback(_done)


# ============================================================
# MovieCard
# ============================================================
class MovieCard(ctk.CTkFrame):
    """Tarjeta individual de película."""

    def __init__(self, master, movie: dict, on_play, **kw):
        super().__init__(master, fg_color=BG_CARD, corner_radius=8, **kw)
        self.movie = movie
        self.on_play = on_play

        # Placeholder mientras carga
        ph = _make_placeholder(POSTER_W, POSTER_H, "Cargando…", "#252525")
        self._ph_img = ctk.CTkImage(light_image=ph, dark_image=ph, size=(POSTER_W, POSTER_H))
        self.poster_label = ctk.CTkLabel(self, image=self._ph_img, text="")
        self.poster_label.pack(padx=6, pady=(6, 2))

        ctk.CTkLabel(self, text=movie["title"], font=(FONT_FAMILY, 13, "bold"),
                      text_color=TEXT_WHITE, wraplength=170).pack(padx=6)
        genres = ", ".join(movie.get("genre", []))
        ctk.CTkLabel(self, text=genres, font=(FONT_FAMILY, 10),
                      text_color=TEXT_GRAY, wraplength=170).pack(padx=6)
        ctk.CTkButton(self, text="▶ Ver más", fg_color=RED_BRAND,
                       hover_color="#b2070f", font=(FONT_FAMILY, 12, "bold"),
                       height=28, command=lambda: self.on_play(self.movie)).pack(padx=6, pady=(4, 8))

        # Descargar póster en segundo plano (vía pool)
        download_poster(movie.get("poster_url", ""), POSTER_W, POSTER_H,
                        movie["id"], self._set_poster)

    def _set_poster(self, ctk_img):
        try:
            self._poster_ref = ctk_img
            self.poster_label.configure(image=ctk_img)
        except Exception:
            pass


# ============================================================
# SmallMovieCard  (para recomendaciones)
# ============================================================
class SmallMovieCard(ctk.CTkFrame):
    def __init__(self, master, movie: dict, on_play, **kw):
        super().__init__(master, fg_color=BG_CARD, corner_radius=6, **kw)
        self.movie = movie
        ph = _make_placeholder(POSTER_SM_W, POSTER_SM_H, "…", "#252525")
        self._ph = ctk.CTkImage(light_image=ph, dark_image=ph, size=(POSTER_SM_W, POSTER_SM_H))
        self.img_lbl = ctk.CTkLabel(self, image=self._ph, text="")
        self.img_lbl.pack(padx=4, pady=(4, 2))
        ctk.CTkLabel(self, text=movie["title"], font=(FONT_FAMILY, 11),
                      text_color=TEXT_WHITE, wraplength=110).pack(padx=4)
        ctk.CTkButton(self, text="▶ Ver más", width=80, height=24, fg_color=RED_BRAND,
                       hover_color="#b2070f", font=(FONT_FAMILY, 11, "bold"),
                       command=lambda: on_play(movie)).pack(pady=(2, 6))
        download_poster(movie.get("poster_url", ""), POSTER_SM_W, POSTER_SM_H,
                        movie["id"], self._set)

    def _set(self, ctk_img):
        try:
            self._ref = ctk_img
            self.img_lbl.configure(image=ctk_img)
        except Exception:
            pass


# ============================================================
# CatalogView
# ============================================================
class CatalogView(ctk.CTkFrame):
    def __init__(self, master, movies, on_play, **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self.all_movies = movies
        self.on_play = on_play
        self.active_genre = None
        self._current_page = 0
        self._filtered: List[dict] = list(movies)
        self._debounce_id = None

        # --- Barra de filtros de género ---
        genres_set = set()
        for m in movies:
            for g in m.get("genre", []):
                genres_set.add(g)
        self.genres = sorted(genres_set)

        filter_frame = ctk.CTkScrollableFrame(self, fg_color=BG_DARK, height=40,
                                               orientation="horizontal")
        filter_frame.pack(fill="x", padx=10, pady=(6, 2))

        self.genre_buttons: Dict[str, ctk.CTkButton] = {}
        btn_all = ctk.CTkButton(filter_frame, text="Todos", width=70, height=28,
                                 fg_color=RED_BRAND, hover_color="#b2070f",
                                 font=(FONT_FAMILY, 11, "bold"),
                                 command=lambda: self._filter_genre(None))
        btn_all.pack(side="left", padx=3)
        self.genre_buttons["__all__"] = btn_all

        for g in self.genres:
            b = ctk.CTkButton(filter_frame, text=g, width=80, height=28,
                               fg_color="#333333", hover_color="#444444",
                               font=(FONT_FAMILY, 11),
                               command=lambda gn=g: self._filter_genre(gn))
            b.pack(side="left", padx=3)
            self.genre_buttons[g] = b

        # --- Grid scrolleable ---
        self.scroll = ctk.CTkScrollableFrame(self, fg_color=BG_DARK)
        self.scroll.pack(fill="both", expand=True, padx=10, pady=6)

        # --- Barra de paginación ---
        self.page_bar = ctk.CTkFrame(self, fg_color=BG_DARK, height=40)
        self.page_bar.pack(fill="x", padx=10, pady=(0, 6))

        self.prev_btn = ctk.CTkButton(self.page_bar, text="← Anterior", width=100, height=30,
                                       fg_color="#333333", hover_color="#444444",
                                       font=(FONT_FAMILY, 11, "bold"),
                                       command=self._prev_page)
        self.prev_btn.pack(side="left", padx=4)

        self.page_label = ctk.CTkLabel(self.page_bar, text="", font=(FONT_FAMILY, 12),
                                        text_color=TEXT_GRAY)
        self.page_label.pack(side="left", expand=True)

        self.next_btn = ctk.CTkButton(self.page_bar, text="Siguiente →", width=100, height=30,
                                       fg_color="#333333", hover_color="#444444",
                                       font=(FONT_FAMILY, 11, "bold"),
                                       command=self._next_page)
        self.next_btn.pack(side="right", padx=4)

        self._cards: List[MovieCard] = []
        self._render_page()

    def _total_pages(self):
        return max(1, -(-len(self._filtered) // PAGE_SIZE))

    def _filter_genre(self, genre):
        self.active_genre = genre
        for key, btn in self.genre_buttons.items():
            if (genre is None and key == "__all__") or key == genre:
                btn.configure(fg_color=RED_BRAND)
            else:
                btn.configure(fg_color="#333333")
        self._filtered = self.all_movies if genre is None else [
            m for m in self.all_movies if genre in m.get("genre", [])]
        self._current_page = 0
        self._render_page()

    def search(self, query: str):
        # Debounce: esperar 300ms tras última tecla
        if self._debounce_id is not None:
            self.after_cancel(self._debounce_id)
        self._debounce_id = self.after(300, lambda: self._do_search(query))

    def _do_search(self, query: str):
        self._debounce_id = None
        q = query.lower().strip()
        base = self.all_movies if not self.active_genre else [
            m for m in self.all_movies if self.active_genre in m.get("genre", [])]
        if q:
            base = [m for m in base if q in m["title"].lower()]
        self._filtered = base
        self._current_page = 0
        self._render_page()

    def _prev_page(self):
        if self._current_page > 0:
            self._current_page -= 1
            self._render_page()

    def _next_page(self):
        if self._current_page < self._total_pages() - 1:
            self._current_page += 1
            self._render_page()

    def _render_page(self):
        for c in self._cards:
            c.destroy()
        self._cards.clear()

        start = self._current_page * PAGE_SIZE
        end = start + PAGE_SIZE
        page_movies = self._filtered[start:end]

        cols = max(4, self.scroll.winfo_width() // 210) if self.scroll.winfo_width() > 100 else 4
        for i, m in enumerate(page_movies):
            card = MovieCard(self.scroll, m, self.on_play)
            card.grid(row=i // cols, column=i % cols, padx=8, pady=8, sticky="n")
            self._cards.append(card)

        # Actualizar controles de paginación
        tp = self._total_pages()
        total = len(self._filtered)
        self.page_label.configure(
            text=f"Página {self._current_page + 1} de {tp}  ·  {total} películas")
        self.prev_btn.configure(state="normal" if self._current_page > 0 else "disabled")
        self.next_btn.configure(state="normal" if self._current_page < tp - 1 else "disabled")

        # Scroll al inicio
        try:
            self.scroll._parent_canvas.yview_moveto(0)
        except Exception:
            pass


# ============================================================
# PlayerView
# ============================================================
class PlayerView(ctk.CTkFrame):
    def __init__(self, master, movie, graph: GraphEngine, user: str, on_back, on_play, on_vote=None, **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self.movie = movie
        self.graph = graph
        self.user = user
        self.on_back = on_back
        self.on_play = on_play
        self.on_vote = on_vote

        wrapper = ctk.CTkScrollableFrame(self, fg_color=BG_DARK)
        wrapper.pack(fill="both", expand=True)

        top = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        top.pack(fill="x", padx=20, pady=10)

        ctk.CTkButton(top, text="← Volver al catálogo", fg_color="#333333",
                       hover_color="#444444", font=(FONT_FAMILY, 13, "bold"),
                       command=on_back).pack(anchor="w")

        content = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        content.pack(fill="x", padx=20, pady=10)

        # Poster grande
        left = ctk.CTkFrame(content, fg_color=BG_DARK)
        left.pack(side="left", padx=(0, 20))
        ph = _make_placeholder(POSTER_BIG_W, POSTER_BIG_H, "Cargando…")
        self._ph_img = ctk.CTkImage(light_image=ph, dark_image=ph, size=(POSTER_BIG_W, POSTER_BIG_H))
        self.poster_lbl = ctk.CTkLabel(left, image=self._ph_img, text="")
        self.poster_lbl.pack()
        download_poster(movie.get("poster_url", ""), POSTER_BIG_W, POSTER_BIG_H,
                        movie["id"], self._set_poster)

        # Info
        right = ctk.CTkFrame(content, fg_color=BG_DARK)
        right.pack(side="left", fill="both", expand=True)

        ctk.CTkLabel(right, text=movie["title"], font=(FONT_FAMILY, 26, "bold"),
                      text_color=TEXT_WHITE, anchor="w").pack(anchor="w", pady=(0, 4))
        meta = f"{movie.get('year', '')}  ·  ⭐ {movie.get('rating', 'N/A')}  ·  {', '.join(movie.get('genre', []))}"
        ctk.CTkLabel(right, text=meta, font=(FONT_FAMILY, 13),
                      text_color=TEXT_GRAY, anchor="w").pack(anchor="w", pady=(0, 10))
        ctk.CTkLabel(right, text=movie.get("description", ""), font=(FONT_FAMILY, 13),
                      text_color=TEXT_WHITE, wraplength=500, justify="left",
                      anchor="nw").pack(anchor="w", pady=(0, 16))

        # Botones like/dislike
        btn_frame = ctk.CTkFrame(right, fg_color=BG_DARK)
        btn_frame.pack(anchor="w", pady=(0, 10))

        self.like_btn = ctk.CTkButton(btn_frame, text="👍 Me gustó", width=150, height=40,
                                       fg_color="#333333", hover_color=GREEN_LIKE,
                                       font=(FONT_FAMILY, 14, "bold"),
                                       command=lambda: self._vote("like"))
        self.like_btn.pack(side="left", padx=(0, 10))

        self.dislike_btn = ctk.CTkButton(btn_frame, text="👎 No me gustó", width=150, height=40,
                                          fg_color="#333333", hover_color=RED_DARK,
                                          font=(FONT_FAMILY, 14, "bold"),
                                          command=lambda: self._vote("dislike"))
        self.dislike_btn.pack(side="left")

        # Verificar voto previo
        self._update_button_states(graph.get_vote(user, movie["id"]))

        # Recomendaciones
        recs = graph.recommend(user, movie["id"])
        if recs:
            rec_frame = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
            rec_frame.pack(fill="x", padx=20, pady=(20, 10))

            has_collab = self._has_collaborative(movie["id"], user)
            label_text = "🎯 Recomendaciones para ti" if has_collab else "🎯 Descubre estas películas"
            ctk.CTkLabel(rec_frame, text=label_text, font=(FONT_FAMILY, 18, "bold"),
                          text_color=TEXT_WHITE).pack(anchor="w", pady=(0, 10))

            rec_grid = ctk.CTkFrame(rec_frame, fg_color=BG_DARK)
            rec_grid.pack(fill="x")
            for i, rm in enumerate(recs):
                SmallMovieCard(rec_grid, rm, self.on_play).grid(row=0, column=i, padx=6, pady=4, sticky="n")

    def _has_collaborative(self, movie_id, user):
        mn = f"movie_{movie_id}"
        if not self.graph.G.has_node(mn):
            return False
        likers = [n for n in self.graph.G.neighbors(mn) if n != user]
        return len(likers) > 0

    def _update_button_states(self, vote):
        """Actualiza colores y estados de los botones según el voto actual."""
        if vote == "like":
            self.like_btn.configure(fg_color=GREEN_LIKE, hover_color="#189e47")
            self.dislike_btn.configure(fg_color="#333333", hover_color=RED_DARK)
        elif vote == "dislike":
            self.dislike_btn.configure(fg_color=RED_DARK, hover_color="#8e0019")
            self.like_btn.configure(fg_color="#333333", hover_color=GREEN_LIKE)
        else:
            self.like_btn.configure(fg_color="#333333", hover_color=GREEN_LIKE)
            self.dislike_btn.configure(fg_color="#333333", hover_color=RED_DARK)

    def _vote(self, kind):
        mid = self.movie["id"]
        current_vote = self.graph.get_vote(self.user, mid)
        
        if current_vote == kind:
            # Quitar voto si se hace click en el mismo
            self.graph.remove_vote(self.user, mid)
            self._update_button_states(None)
            return  # No disparamos recomendaciones si solo quitamos el voto
        
        # Si es un voto nuevo o cambio de voto
        if kind == "like":
            self.graph.add_like(self.user, mid)
        else:
            self.graph.add_dislike(self.user, mid)
        
        self._update_button_states(kind)
        
        # Guardar estado (deshabilitado para reinicio en cada ejecución)
        # likes, dislikes = self.graph.export()
        # DataManager.save_graph_data(likes, dislikes)
        
        # Disparar flujo de recomendación (solo al dar like/dislike nuevo)
        if self.on_vote:
            self.on_vote(kind, self.movie)

    def _set_poster(self, ctk_img):
        try:
            self._poster_ref = ctk_img
            self.poster_lbl.configure(image=ctk_img)
        except Exception:
            pass


# ============================================================
# LoadingView
# ============================================================
class LoadingView(ctk.CTkFrame):
    """Pantalla de carga animada mientras se procesan recomendaciones."""

    def __init__(self, master, message="Analizando gustos similares", **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self._message = message
        self._dots = 0
        self._running = True

        spacer = ctk.CTkFrame(self, fg_color=BG_DARK, height=200)
        spacer.pack()

        # Spinner visual
        self.spinner_label = ctk.CTkLabel(self, text="⏳", font=(FONT_FAMILY, 48),
                                           text_color=RED_BRAND)
        self.spinner_label.pack(pady=(0, 16))

        self.msg_label = ctk.CTkLabel(self, text=message + "...",
                                       font=(FONT_FAMILY, 20, "bold"),
                                       text_color=TEXT_WHITE)
        self.msg_label.pack(pady=(0, 8))

        self.sub_label = ctk.CTkLabel(self, text="Buscando usuarios con gustos similares y calculando recomendaciones",
                                       font=(FONT_FAMILY, 13),
                                       text_color=TEXT_GRAY)
        self.sub_label.pack()

        self._animate()

    def _animate(self):
        if not self._running:
            return
        self._dots = (self._dots % 3) + 1
        icons = ["⏳", "🔍", "🎯", "✨"]
        icon = icons[(self._dots - 1) % len(icons)]
        try:
            self.spinner_label.configure(text=icon)
            self.msg_label.configure(text=self._message + "." * self._dots)
        except Exception:
            return
        self.after(400, self._animate)

    def stop(self):
        self._running = False


# ============================================================
# RecommendationResultsView
# ============================================================
class RecommendationResultsView(ctk.CTkFrame):
    """Vista de resultados de recomendación tras un voto (like/dislike)."""

    def __init__(self, master, movie: dict, kind: str, recommendations: List[dict],
                 on_back, on_play, **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self.on_back = on_back
        self.on_play = on_play

        wrapper = ctk.CTkScrollableFrame(self, fg_color=BG_DARK)
        wrapper.pack(fill="both", expand=True)

        # Botón volver
        top = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        top.pack(fill="x", padx=20, pady=10)
        ctk.CTkButton(top, text="← Volver al catálogo", fg_color="#333333",
                       hover_color="#444444", font=(FONT_FAMILY, 13, "bold"),
                       command=on_back).pack(anchor="w")

        # Título y Grid (Solo si hay recomendaciones)
        if recommendations:
            if kind == "like":
                title_text = f'Porque te gustó "{movie["title"]}"...'
                subtitle = "Usuarios con gustos similares también disfrutaron estas películas"
                icon = "👍"
            else:
                title_text = f'Otros que tampoco disfrutaron "{movie["title"]}" sí disfrutaron...'
                subtitle = "Basado en usuarios que compartieron tu opinión sobre esta película"
                icon = "👎"

            header = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
            header.pack(fill="x", padx=20, pady=(10, 4))

            ctk.CTkLabel(header, text=f"{icon} {title_text}",
                          font=(FONT_FAMILY, 22, "bold"),
                          text_color=TEXT_WHITE, wraplength=900,
                          anchor="w", justify="left").pack(anchor="w")

            ctk.CTkLabel(header, text=subtitle,
                          font=(FONT_FAMILY, 13),
                          text_color=TEXT_GRAY, anchor="w").pack(anchor="w", pady=(4, 10))

            grid_frame = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
            grid_frame.pack(fill="x", padx=20, pady=10)

            cols = 6
            for i, rm in enumerate(recommendations):
                card = MovieCard(grid_frame, rm, on_play)
                card.grid(row=i // cols, column=i % cols, padx=8, pady=8, sticky="n")
        else:
            # Si no hay nada, mostrar un mensaje mínimo o nada. El usuario pidió "que no aparezca nada".
            # Pero necesitamos al menos el botón para volver.
            pass

        # Botón volver abajo
        ctk.CTkButton(wrapper, text="← Volver al catálogo", fg_color="#333333",
                       hover_color="#444444", font=(FONT_FAMILY, 13, "bold"),
                       height=36, command=on_back).pack(padx=20, pady=(10, 20))


# ============================================================
# Vote history views
# ============================================================
class VoteHistoryView(ctk.CTkFrame):
    """Muestra el historial de likes/dislikes del usuario actual con pósters."""

    def __init__(self, master, graph: GraphEngine, user: str, on_back, on_play, **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self.graph = graph
        self.user = user
        self.on_back = on_back
        self.on_play = on_play

        wrapper = ctk.CTkScrollableFrame(self, fg_color=BG_DARK)
        wrapper.pack(fill="both", expand=True)

        top = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        top.pack(fill="x", padx=20, pady=10)
        ctk.CTkButton(top, text="← Volver", fg_color="#333333",
                       hover_color="#444444", font=(FONT_FAMILY, 13, "bold"),
                       command=on_back).pack(anchor="w")

        title = ctk.CTkLabel(top, text=f"Historial de votos — {user}",
                              font=(FONT_FAMILY, 20, "bold"), text_color=TEXT_WHITE)
        title.pack(anchor="w", pady=(8, 0))

        likes = sorted(self.graph.likes.get(user, set()))
        dislikes = sorted(self.graph.dislikes.get(user, set()))

        body = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        body.pack(fill="both", expand=True, padx=20, pady=10)

        left = ctk.CTkFrame(body, fg_color=BG_DARK)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        ctk.CTkLabel(left, text="👍 Likes", font=(FONT_FAMILY, 16, "bold"), text_color=TEXT_WHITE).pack(anchor="w")
        if likes:
            grid = ctk.CTkFrame(left, fg_color=BG_DARK)
            grid.pack(fill="both", pady=(8, 0))
            cols = 4
            for i, mid in enumerate(likes):
                movie = self.graph.movies.get(mid)
                if movie:
                    SmallMovieCard(grid, movie, self.on_play).grid(row=i // cols, column=i % cols, padx=6, pady=6)
                else:
                    ctk.CTkLabel(grid, text=mid, font=(FONT_FAMILY, 12), text_color=TEXT_GRAY).grid(row=i // cols, column=i % cols, padx=6, pady=6)
        else:
            ctk.CTkLabel(left, text="(Sin likes)", font=(FONT_FAMILY, 12), text_color=TEXT_DIM).pack(anchor="w", pady=4)

        right = ctk.CTkFrame(body, fg_color=BG_DARK)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        ctk.CTkLabel(right, text="👎 Dislikes", font=(FONT_FAMILY, 16, "bold"), text_color=TEXT_WHITE).pack(anchor="w")
        if dislikes:
            grid2 = ctk.CTkFrame(right, fg_color=BG_DARK)
            grid2.pack(fill="both", pady=(8, 0))
            cols2 = 4
            for i, mid in enumerate(dislikes):
                movie = self.graph.movies.get(mid)
                if movie:
                    SmallMovieCard(grid2, movie, self.on_play).grid(row=i // cols2, column=i % cols2, padx=6, pady=6)
                else:
                    ctk.CTkLabel(grid2, text=mid, font=(FONT_FAMILY, 12), text_color=TEXT_GRAY).grid(row=i // cols2, column=i % cols2, padx=6, pady=6)
        else:
            ctk.CTkLabel(right, text="(Sin dislikes)", font=(FONT_FAMILY, 12), text_color=TEXT_DIM).pack(anchor="w", pady=4)


class AllUsersVotesView(ctk.CTkFrame):
    """Muestra likes y dislikes de todos los usuarios conocidos con pósters."""

    def __init__(self, master, graph: GraphEngine, on_back, on_play, **kw):
        super().__init__(master, fg_color=BG_DARK, **kw)
        self.graph = graph
        self.on_back = on_back
        self.on_play = on_play

        wrapper = ctk.CTkScrollableFrame(self, fg_color=BG_DARK)
        wrapper.pack(fill="both", expand=True)

        top = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        top.pack(fill="x", padx=20, pady=10)
        ctk.CTkButton(top, text="← Volver", fg_color="#333333",
                       hover_color="#444444", font=(FONT_FAMILY, 13, "bold"),
                       command=on_back).pack(anchor="w")

        title = ctk.CTkLabel(top, text="Votos de todos los usuarios",
                              font=(FONT_FAMILY, 20, "bold"), text_color=TEXT_WHITE)
        title.pack(anchor="w", pady=(8, 0))

        body = ctk.CTkFrame(wrapper, fg_color=BG_DARK)
        body.pack(fill="both", expand=True, padx=20, pady=10)

        users = sorted(set(list(self.graph.likes.keys()) + list(self.graph.dislikes.keys())))
        if not users:
            ctk.CTkLabel(body, text="(No hay votos registrados)", font=(FONT_FAMILY, 13), text_color=TEXT_DIM).pack()
            return

        for u in users:
            block = ctk.CTkFrame(body, fg_color="#1b1b1b", corner_radius=6)
            block.pack(fill="x", pady=6)
            header = ctk.CTkLabel(block, text=u, font=(FONT_FAMILY, 14, "bold"), text_color=TEXT_WHITE)
            header.pack(anchor="w", padx=8, pady=(6, 0))

            likes = sorted(self.graph.likes.get(u, set()))
            dislikes = sorted(self.graph.dislikes.get(u, set()))

            sub = ctk.CTkFrame(block, fg_color="#1b1b1b")
            sub.pack(fill="x", padx=8, pady=(4, 8))
            left = ctk.CTkFrame(sub, fg_color="#1b1b1b")
            left.pack(side="left", fill="both", expand=True)
            ctk.CTkLabel(left, text=f"👍 {len(likes)}", font=(FONT_FAMILY, 12, "bold"), text_color=GREEN_LIKE).pack(anchor="w")
            if likes:
                grid = ctk.CTkFrame(left, fg_color="#1b1b1b")
                grid.pack(fill="x")
                cols = 6
                for i, mid in enumerate(likes):
                    movie = self.graph.movies.get(mid)
                    if movie:
                        SmallMovieCard(grid, movie, self.on_play).grid(row=i // cols, column=i % cols, padx=4, pady=4)
                    else:
                        ctk.CTkLabel(grid, text=mid, font=(FONT_FAMILY, 11), text_color=TEXT_GRAY).grid(row=i // cols, column=i % cols, padx=4, pady=4)

            right = ctk.CTkFrame(sub, fg_color="#1b1b1b")
            right.pack(side="left", fill="both", expand=True)
            ctk.CTkLabel(right, text=f"👎 {len(dislikes)}", font=(FONT_FAMILY, 12, "bold"), text_color=RED_DARK).pack(anchor="w")
            if dislikes:
                grid2 = ctk.CTkFrame(right, fg_color="#1b1b1b")
                grid2.pack(fill="x")
                cols2 = 6
                for i, mid in enumerate(dislikes):
                    movie = self.graph.movies.get(mid)
                    if movie:
                        SmallMovieCard(grid2, movie, self.on_play).grid(row=i // cols2, column=i % cols2, padx=4, pady=4)
                    else:
                        ctk.CTkLabel(grid2, text=mid, font=(FONT_FAMILY, 11), text_color=TEXT_GRAY).grid(row=i // cols2, column=i % cols2, padx=4, pady=4)


# ============================================================
# SIRMApp
# ============================================================
class SIRMApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("🎬 SIRM")
        self.geometry("1280x720")
        self.minsize(1280, 720)
        self.configure(fg_color=BG_DARK)

        # Datos
        self.movies = DataManager.load_movies()
        self.graph = GraphEngine(self.movies)
        # Se comentan estas líneas para que los likes/dislikes se reinicien en cada ejecución
        # graph_data = DataManager.load_graph_data()
        # self.graph.load_state(graph_data)
        self.current_user = USERS[0]
        
        # Cargar datos de la comunidad (fijos)
        self.fixed_graph_data = DataManager.load_fixed_graph_data()
        self.community_enabled = False

        # --- Barra superior ---
        self.topbar = ctk.CTkFrame(self, fg_color=RED_BRAND, height=52, corner_radius=0)
        self.topbar.pack(fill="x")
        self.topbar.pack_propagate(False)

        ctk.CTkLabel(self.topbar, text="🎬 SIRM",
                      font=(FONT_FAMILY, 22, "bold"), text_color=TEXT_WHITE).pack(side="left", padx=16)

        # Selector de usuario
        right_bar = ctk.CTkFrame(self.topbar, fg_color="transparent")
        right_bar.pack(side="right", padx=12)

        # Comunidad Switch
        self.comm_var = ctk.BooleanVar(value=False)
        comm_switch = ctk.CTkSwitch(right_bar, text="Simular Comunidad", 
                                     variable=self.comm_var,
                                     command=self._toggle_community,
                                     font=(FONT_FAMILY, 12, "bold"),
                                     progress_color=GREEN_LIKE,
                                     button_color="#8a0710",
                                     button_hover_color="#6e0510")
        comm_switch.pack(side="left", padx=(0, 20))

        ctk.CTkLabel(right_bar, text="👤", font=(FONT_FAMILY, 16),
                      text_color=TEXT_WHITE).pack(side="left", padx=(0, 4))
        self.user_var = ctk.StringVar(value=self.current_user)
        user_menu = ctk.CTkOptionMenu(right_bar, variable=self.user_var, values=USERS,
                                       width=130, height=30, fg_color="#b2070f",
                                       button_color="#8a0710", button_hover_color="#6e0510",
                                       font=(FONT_FAMILY, 12), command=self._switch_user)
        user_menu.pack(side="left", padx=(0, 12))

        # Búsqueda
        self.search_var = ctk.StringVar()
        self.search_var.trace_add("write", self._on_search)
        search_entry = ctk.CTkEntry(right_bar, textvariable=self.search_var,
                                     placeholder_text="🔍 Buscar película…",
                                     width=220, height=30, fg_color="#1a1a1a",
                                     border_color="#444444", text_color=TEXT_WHITE,
                                     font=(FONT_FAMILY, 12))
        search_entry.pack(side="left")
        
        # Botones de historial y votos de usuarios
        ctk.CTkButton(right_bar, text="Historial votos", width=140, height=30,
                   fg_color="#333333", hover_color="#444444",
                   font=(FONT_FAMILY, 11, "bold"),
                   command=self._show_vote_history).pack(side="left", padx=(10, 6))

        ctk.CTkButton(right_bar, text="Votos usuarios", width=130, height=30,
                   fg_color="#333333", hover_color="#444444",
                   font=(FONT_FAMILY, 11, "bold"),
                   command=self._show_all_votes).pack(side="left", padx=(0, 8))

        # --- Contenedor principal ---
        self.container = ctk.CTkFrame(self, fg_color=BG_DARK)
        self.container.pack(fill="both", expand=True)

        self.current_view = None
        self._show_catalog()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _switch_user(self, user):
        self.current_user = user
        if isinstance(self.current_view, CatalogView):
            self._show_catalog()

    def _on_search(self, *_):
        if isinstance(self.current_view, CatalogView):
            self.current_view.search(self.search_var.get())

    def _toggle_community(self):
        enabled = self.comm_var.get()
        self.community_enabled = enabled
        if enabled:
            self.graph.load_state(self.fixed_graph_data, is_community=True)
        else:
            self.graph.clear_community_data(self.fixed_graph_data)
        
        # Refrescar vista actual para aplicar cambios en recomendaciones
        if isinstance(self.current_view, PlayerView):
            # Recargar la película actual para ver las nuevas recomendaciones
            movie = self.current_view.movie
            self._play_movie(movie)
        elif isinstance(self.current_view, CatalogView):
            self._show_catalog()

    def _show_catalog(self):
        if self.current_view:
            self.current_view.destroy()
        self.current_view = CatalogView(self.container, self.movies, self._play_movie)
        self.current_view.pack(fill="both", expand=True)

    def _show_vote_history(self):
        if self.current_view:
            self.current_view.destroy()
        self.current_view = VoteHistoryView(self.container, self.graph, self.current_user, self._show_catalog, self._play_movie)
        self.current_view.pack(fill="both", expand=True)

    def _show_all_votes(self):
        if self.current_view:
            self.current_view.destroy()
        self.current_view = AllUsersVotesView(self.container, self.graph, self._show_catalog, self._play_movie)
        self.current_view.pack(fill="both", expand=True)

    def _play_movie(self, movie):
        if self.current_view:
            self.current_view.destroy()
        self.current_view = PlayerView(self.container, movie, self.graph,
                                        self.current_user, self._show_catalog,
                                        self._play_movie, self._process_vote)
        self.current_view.pack(fill="both", expand=True)

    def _process_vote(self, kind, movie):
        """Muestra pantalla de carga y procesa recomendaciones en background."""
        if self.current_view:
            self.current_view.destroy()

        # Mostrar pantalla de carga
        loading = LoadingView(self.container)
        loading.pack(fill="both", expand=True)
        self.current_view = loading
        self.update_idletasks()

        # Procesar en background
        def _compute():
            if kind == "like":
                recs = self.graph.recommend_by_like(self.current_user, movie["id"])
            else:
                recs = self.graph.recommend_by_dislike(self.current_user, movie["id"])
            # Volver al hilo principal para actualizar UI
            self.after(0, lambda: self._show_recommendations(movie, kind, recs))

        threading.Thread(target=_compute, daemon=True).start()

    def _show_recommendations(self, movie, kind, recommendations):
        """Reemplaza la pantalla de carga con los resultados."""
        if self.current_view:
            if isinstance(self.current_view, LoadingView):
                self.current_view.stop()
            self.current_view.destroy()
        self.current_view = RecommendationResultsView(
            self.container, movie, kind, recommendations,
            self._show_catalog, self._play_movie
        )
        self.current_view.pack(fill="both", expand=True)

    def _on_close(self):
        # likes, dislikes = self.graph.export()
        # DataManager.save_graph_data(likes, dislikes)
        self.destroy()


# ============================================================
# Punto de entrada
# ============================================================
if __name__ == "__main__":
    app = SIRMApp()
    app.mainloop()

