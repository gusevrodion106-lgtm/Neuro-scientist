set dotenv-load := true

default:
    @just --list

# Поднять собранные контейнеры
up:
    docker compose up -d

# Собрать контейнеры
build:
    docker compose build

# Опустить контейнеры
down:
    docker compose down

# Удалить контейнеры
clean:
    docker compose down --rmi all --volumes --remove-orphans
