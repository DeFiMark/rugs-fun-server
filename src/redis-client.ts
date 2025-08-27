import Redis from 'ioredis';
// This creates a reusable connection to your Redis server
export const redis = new Redis();