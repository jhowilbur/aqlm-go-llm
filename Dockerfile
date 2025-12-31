# Stage 1: Builder
FROM golang:1.25-alpine AS builder

# Install git if dependencies need to be fetched (alpine doesn't include it by default, ensuring it's there safe-guards `go mod download`)
# In this case, standard go modules might not need git if using proxy, but it's good practice.
RUN apk add --no-cache git

WORKDIR /app

# Copy dependency files first for caching
COPY go.mod go.sum ./
RUN go mod download

# Copy the rest of the source code
COPY . .

# Build the binary
# - CGO_ENABLED=0: Static binary
# - -ldflags="-s -w": Strip invalid symbols and debug info for smaller size
RUN CGO_ENABLED=0 GOOS=linux go build -ldflags="-s -w" -o aqlm-inference .

# Stage 2: Final Minimal Image
FROM scratch

WORKDIR /app

# Copy the binary from builder
COPY --from=builder /app/aqlm-inference .

# The application expects ./models to exist. 
# We explicitly do NOT copy models here as requested.
# Users should mount them via volume: -v $(pwd)/models:/app/models

# Run the binary
ENTRYPOINT ["./aqlm-inference"]
