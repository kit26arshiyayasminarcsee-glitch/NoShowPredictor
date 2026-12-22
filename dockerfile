FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY predictor.cpp .
COPY httplib.h .
COPY model.txt .
COPY public ./public

RUN g++ -std=c++17 -O2 -pthread predictor.cpp -o predictor

EXPOSE 10000

CMD ["./predictor"]