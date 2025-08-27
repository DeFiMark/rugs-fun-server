// src/server.ts
import express from 'express';
import http from 'http';
import { Server } from 'socket.io';
import crypto from 'crypto';
import dotenv from 'dotenv';
import { SiweMessage, generateNonce } from 'siwe';
import jwt from 'jsonwebtoken';
import pool from './db';
import rateLimit from 'express-rate-limit';
import { authMiddleware, AuthenticatedRequest } from './authMiddleware';
import Decimal from 'decimal.js';
import { z } from 'zod';
import { redis } from './redis-client';
import { supabase } from './supabase-client';
import logger from './logger';

type DecimalInstance = InstanceType<typeof Decimal>;

// --- NEW: Player state is now a single object per player per round.
interface PlayerState {
    userAddress: string;
    totalTokens: DecimalInstance; // Total number of tokens/units held
    totalCost: DecimalInstance;   // Total APE spent to acquire those tokens
}

const sellingPlayers = new Set<string>();
const buyingPlayers = new Set<string>();

// --- NEW: Zod Schemas for Buy and Sell actions
const BuySchema = z.object({
    amount: z.string()
        .trim()
        .min(1, { message: "Amount is required" })
        .refine(val => !isNaN(parseFloat(val)) && parseFloat(val) > 0, {
            message: "Amount must be a positive number",
        }),
});

const SellSchema = z.object({
    tokens: z.string()
        .trim()
        .min(1, { message: "Token amount is required" })
        .refine(val => !isNaN(parseFloat(val)) && parseFloat(val) > 0, {
            message: "Token amount must be a positive number",
        }),
});

// Schema for the /api/nonce endpoint
export const NonceSchema = z.object({
  // Ensures the address is a string and matches the 0x... 42-character hex format
  address: z.string().trim().regex(/^0x[a-fA-F0-9]{40}$/, {
    message: "Invalid Ethereum address format",
  }),
});

// Schema for the /api/login endpoint
export const LoginSchema = z.object({
  message: z.any(),
  // Ensures the signature is a 0x... hex string
  signature: z.string().trim().regex(/^0x[a-fA-F0-9]+$/, {
    message: "Invalid signature format",
  }),
});

// Load the correct .env file based on the environment
dotenv.config({ path: '.env.production' });
const app = express();
app.use(express.json());
const server = http.createServer(app);

const PORT = process.env.PORT || 4000;
const io = new Server(server);

// --- NEW: Game Configuration Constants ---
// These are the most important values for tuning your game's economy and feel.

// Game Loop Timing
const GAME_TICK_MS = 10; // How often the price updates (10 ms)
const GAME_PREPARING_TIME_MS = 10000; // Time before a new round starts (10 seconds)

// Geometric Brownian Motion (GBM) Parameters
const GBM_INITIAL_PRICE = 1.0;
const GBM_MU = -0.01; // Negative drift (μ). A slight downward pressure to ensure house edge.
const GBM_SIGMA = 0.25; // Volatility (σ). Higher means more dramatic price swings.

// Dynamic Crash Probability Parameters
const BASE_CRASH_PROB_PER_TICK = 0.001; // Base chance to crash each second (0.1%)
const MAX_CRASH_PROB_PER_TICK = 0.20;   // Max chance to crash when liability is high (20%)
const LIABILITY_SENSITIVITY_K = 0.005; // How quickly the crash probability rises with liability.
const LIABILITY_INFLECTION_POINT = 1000; // The liability amount ($) where crash probability is halfway to its max.

// Mean Reversion (Ornstein-Uhlenbeck) Parameters
const OU_LONG_TERM_MEAN = 1.00; // The price the chart is gently pulled towards (μ).
// A LOW value (e.g., 0.05-0.2) is CRITICAL for a subtle effect.
// A HIGH value (e.g., 0.9) would cause rapid oscillation.
const OU_REVERSION_SPEED = 0.1; // The "gravity" or "snap-back" strength (θ).
const MIN_PRICE = 0.000001;
const MEAN_REDUCTION_AMOUNT = 0.00001;
const MEAN_REDUCTION_PROBABILITY = 0.25; // Probability of reducing the mean
// --- END: Game Configuration Constants ---


io.on('connection', (socket) => {
    logger.info(`New client connected: ${socket.id}`);
    socket.on('disconnect', () => {
        logger.info(`Client disconnected: ${socket.id}`);
    });
});

const nonceLimiter = rateLimit({
    windowMs: 60 * 1000, // 1 minute
    max: 10, // Limit each IP to 10 requests per windowMs
    message: 'Too many nonce requests from this IP, please try again after a minute',
    standardHeaders: true, // Return rate limit info in the `RateLimit-*` headers
    legacyHeaders: false, // Disable the `X-RateLimit-*` headers
});

// Stricter limiter for login attempts to prevent brute-force attacks
const loginLimiter = rateLimit({
    windowMs: 15 * 60 * 1000, // 15 minutes
    max: 5, // Limit each IP to 5 login requests per 15 minutes
    message: 'Too many login attempts from this IP, please try again after 15 minutes',
    standardHeaders: true, // Return rate limit info in the `RateLimit-*` headers
    legacyHeaders: false, // Disable the `X-RateLimit-*` headers
});

// Limiter for placing bets
const betLimiter = rateLimit({
    windowMs: 10 * 1000, // 10 seconds
    max: 10, // Allow a reasonable number of bet attempts per 10 seconds
    message: 'Too many bet requests from this IP, please try again after 10 seconds',
    standardHeaders: true, // Return rate limit info in the `RateLimit-*` headers
    legacyHeaders: false, // Disable the `X-RateLimit-*` headers
});


/**
 * Uses the Box-Muller transform to generate two standard normal random variables.
 * We only use one of them.
 */
function getNormalRandom(): number {
    let u = 0, v = 0;
    while (u === 0) u = Math.random(); //Converting [0,1) to (0,1)
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

/**
 * Calculates the next price based on the Ornstein-Uhlenbeck process.
 * @param S - The current price.
 * @param mu - The long-term mean the price reverts to.
 * @param theta - The speed of reversion.
 * @param sigma - The volatility.
 * @param dt - The time step (delta t).
 * @returns The next price.
 */
function generateNextMeanRevertingPrice(S: number, mu: number, theta: number, sigma: number, dt: number): number {
    const Z = getNormalRandom(); // Same random variable from a standard normal distribution
    
    // The "reversion" part: this term pulls the price towards the mean (mu).
    // The pull is stronger the farther away S is from mu.
    const reversion = theta * (mu - S) * dt;
    
    // The "random walk" part, identical to GBM's diffusion
    const diffusion = sigma * Z * Math.sqrt(dt);

    const nextPrice = S + reversion + diffusion;
    
    return Math.max(nextPrice, MIN_PRICE); // Prevent price from going negative
}

/**
 * Calculates the next price based on the Geometric Brownian Motion formula.
 * @param S - The current price.
 * @param mu - The drift rate.
 * @param sigma - The volatility.
 * @param dt - The time step (delta t).
 * @returns The next price.
 */
function generateNextPrice(S: number, mu: number, sigma: number, dt: number): number {
    const Z = getNormalRandom(); // The random variable from a standard normal distribution
    const drift = (mu - (sigma ** 2) / 2) * dt;
    const diffusion = sigma * Z * Math.sqrt(dt);
    const nextPrice = S * Math.exp(drift + diffusion);
    // Ensure price doesn't go to some absurdly low value
    if (nextPrice < MIN_PRICE) {
        return MIN_PRICE;
    } else if (nextPrice > 1_000) {
        return 1_000;
    }
    return nextPrice;    
}

async function calculateHouseLiability(currentPrice: DecimalInstance): Promise<DecimalInstance> {
    let totalLiability = new Decimal(0);
    const activePlayers = await redis.smembers('game:round:active_players'); // Use SMEMBERS

    if (activePlayers.length === 0) {
        return totalLiability;
    }

    // Using a pipeline for efficiency if there are many players
    const pipeline = redis.pipeline();
    // Construct keys from the list of active players
    activePlayers.forEach(address => pipeline.hgetall(`game:round:player:${address}`));
    const playerStates = await pipeline.exec();

    for (const [, state] of playerStates) {
        if (state && 'totalTokens' in state && 'totalCost' in state) {
            const totalTokens = new Decimal(state.totalTokens);
            const totalCost = new Decimal(state.totalCost);

            const currentValue = totalTokens.times(currentPrice);
            const profit = currentValue.minus(totalCost);

            if (profit.isPositive()) {
                totalLiability = totalLiability.plus(profit);
            }
        }
    }
    return totalLiability;
}

// --- NEW: Core function to calculate the dynamic crash probability
/**
 * Calculates the probability of a crash for the current tick using a logistic function.
 * @param liability - The current house liability.
 * @returns A probability between BASE_CRASH_PROB and MAX_CRASH_PROB.
 */
function calculateCrashProbability(liability: DecimalInstance): number {
    const liab = liability.toNumber();
    const prob = BASE_CRASH_PROB_PER_TICK + (MAX_CRASH_PROB_PER_TICK - BASE_CRASH_PROB_PER_TICK) /
        (1 + Math.exp(-LIABILITY_SENSITIVITY_K * (liab - LIABILITY_INFLECTION_POINT)));
    return prob;
}

function sha256(seed: string): string {
  return crypto.createHash('sha256').update(seed).digest('hex');
}

app.post('/api/buy', betLimiter, authMiddleware, async (req: AuthenticatedRequest, res: Response) => {
    const userAddress = req.user!.address.toLowerCase();

    // Atomic lock to prevent concurrent buy orders from the same user
    if (buyingPlayers.has(userAddress)) {
        return res.status(429).json({ error: 'A buy order is already being processed.' });
    }

    try {
        buyingPlayers.add(userAddress);

        // 1. --- VALIDATE INPUT ---
        const validation = BuySchema.safeParse(req.body);
        if (!validation.success) {
            throw { status: 400, message: 'Invalid input.', details: validation.error.issues };
        }
        const { amount } = validation.data;
        const spendAmount = new Decimal(amount);

        // 2. --- VALIDATE GAME STATE ---
        const phase = await redis.hget('game:state', 'phase');
        const currentPriceStr = await redis.hget('game:state', 'current_price');

        if (phase !== 'running' || !currentPriceStr) {
            throw { status: 400, message: 'The market is currently closed.' };
        }
        const currentPrice = new Decimal(currentPriceStr);
        const tokensToBuy = spendAmount.dividedBy(currentPrice);

        // 3. --- DATABASE TRANSACTION ---
        const client = await pool.connect();
        let newBalance: DecimalInstance;
        try {
            await client.query('BEGIN');

            // Lock the user's row to prevent race conditions on their balance
            const userResult = await client.query('SELECT balance FROM users WHERE address = $1 FOR UPDATE', [userAddress]);
            if (userResult.rowCount === 0) {
                throw { status: 404, message: 'User not found.' };
            }
            const userBalance = new Decimal(userResult.rows[0].balance);

            // Check for sufficient funds
            if (userBalance.lessThan(spendAmount)) {
                throw { status: 400, message: 'Insufficient funds.' };
            }

            // Deduct the cost from the user's balance
            newBalance = userBalance.minus(spendAmount);
            await client.query('UPDATE users SET balance = $1 WHERE address = $2', [newBalance.toFixed(), userAddress]);

            // Log this transaction. Using the 'bets' table for simplicity.
            // A negative bet_amount could signify a buy (money out).
            await client.query(
                'INSERT INTO bets (user_address, bet_amount) VALUES ($1, $2)',
                [userAddress, spendAmount.negated().toFixed()]
            );

            await client.query('COMMIT');
        } catch (dbError) {
            await client.query('ROLLBACK');
            throw dbError; // Re-throw to be caught by the outer catch block
        } finally {
            client.release();
        }

        // 4. --- UPDATE PLAYER STATE IN REDIS ---
        const playerKey = `game:round:player:${userAddress}`;
        const currentState = await redis.hgetall(playerKey);

        // If it's their first buy, add them to the active players set
        if (!currentState.totalTokens) {
            await redis.sadd('game:round:active_players', userAddress);
        }

        const oldTokens = new Decimal(currentState.totalTokens || 0);
        const oldCost = new Decimal(currentState.totalCost || 0);

        const newTotalTokens = oldTokens.plus(tokensToBuy);
        const newTotalCost = oldCost.plus(spendAmount);

        await redis.hmset(playerKey, {
            totalTokens: newTotalTokens.toFixed(),
            totalCost: newTotalCost.toFixed()
        });

        // 5. --- EMIT & RESPOND ---
        io.emit('chart:buy', {
            user: userAddress,
            amount: spendAmount.toFixed(2),
            price: currentPrice.toFixed(4),
            tokensReceived: tokensToBuy.toDP(4).toString()
        });

        res.status(200).json({
            success: true,
            message: 'Buy successful!',
            tokensReceived: tokensToBuy.toDP(4).toString(),
            newTotalTokens: newTotalTokens.toDP(4).toString(),
            newBalance: newBalance.toNumber()
        });

    } catch (error: any) {
        logger.error(`Buy failed for ${userAddress}:`, error);
        const status = error.status || 500;
        const message = error.message || 'Failed to open position.';
        res.status(status).json({ error: message, details: error.details });
    } finally {
        buyingPlayers.delete(userAddress); // Release the lock
    }
});


// --- REWORKED & COMPLETE: Sell endpoint for the token model ---
app.post('/api/sell', betLimiter, authMiddleware, async (req: AuthenticatedRequest, res: Response) => {
    const userAddress = req.user!.address.toLowerCase();

    // Atomic lock to prevent concurrent sell orders
    if (sellingPlayers.has(userAddress)) {
        return res.status(429).json({ error: 'A sell order is already in progress.' });
    }

    try {
        sellingPlayers.add(userAddress);

        // 1. --- VALIDATE INPUT ---
        const validation = SellSchema.safeParse(req.body);
        if (!validation.success) {
            throw { status: 400, message: 'Invalid input.', details: validation.error.issues };
        }
        const { tokens } = validation.data;
        const tokensToSell = new Decimal(tokens);

        // 2. --- VALIDATE GAME & PLAYER STATE ---
        const phase = await redis.hget('game:state', 'phase');
        const currentPriceStr = await redis.hget('game:state', 'current_price');

        if (phase !== 'running' || !currentPriceStr) {
            throw { status: 400, message: 'The market is currently closed.' };
        }

        const playerKey = `game:round:player:${userAddress}`;
        const currentState = await redis.hgetall(playerKey);

        if (!currentState.totalTokens) {
            throw { status: 404, message: 'You have no tokens to sell.' };
        }

        const currentTotalTokens = new Decimal(currentState.totalTokens);
        if (currentTotalTokens.lessThan(tokensToSell)) {
            throw { status: 400, message: 'Insufficient token balance.' };
        }
        
        const currentPrice = new Decimal(currentPriceStr);
        const payoutAmount = tokensToSell.times(currentPrice);

        // 3. --- DATABASE TRANSACTION ---
        const client = await pool.connect();
        let newBalance: DecimalInstance;
        try {
            await client.query('BEGIN');

            // Add the payout to the user's balance and return the new balance
            const balanceUpdateResult = await client.query(
                'UPDATE users SET balance = balance + $1 WHERE address = $2 RETURNING balance',
                [payoutAmount.toFixed(), userAddress]
            );
            newBalance = new Decimal(balanceUpdateResult.rows[0].balance);
            
            // Log this transaction. A positive value could signify a sell (money in).
            await client.query(
                'INSERT INTO bets (user_address, final_payout) VALUES ($1, $2)',
                [userAddress, payoutAmount.toFixed()]
            );

            await client.query('COMMIT');
        } catch (dbError) {
            await client.query('ROLLBACK');
            throw dbError;
        } finally {
            client.release();
        }

        // 4. --- UPDATE PLAYER STATE IN REDIS ---
        const currentTotalCost = new Decimal(currentState.totalCost);

        // Reduce cost proportionally to maintain the correct average cost basis
        const proportionOfTokensSold = tokensToSell.dividedBy(currentTotalTokens);
        const costOfSoldTokens = currentTotalCost.times(proportionOfTokensSold);

        const newTotalTokens = currentTotalTokens.minus(tokensToSell);
        const newTotalCost = currentTotalCost.minus(costOfSoldTokens);

        // If the player sold all their tokens (or a negligible amount remains),
        // remove them from the round to clean up state.
        if (newTotalTokens.isZero() || newTotalTokens.abs().lessThan("1e-8")) {
            await redis.del(playerKey);
            await redis.srem('game:round:active_players', userAddress); // Remove them from the set
        } else {
            await redis.hmset(playerKey, {
                totalTokens: newTotalTokens.toFixed(),
                totalCost: newTotalCost.toFixed(),
            });
        }

        // 5. --- EMIT & RESPOND ---
        io.emit('chart:sell', {
            user: userAddress,
            payout: payoutAmount.toFixed(2),
            price: currentPrice.toFixed(4),
            tokensSold: tokensToSell.toDP(4).toString()
        });

        res.status(200).json({
            success: true,
            message: 'Sell successful!',
            payout: payoutAmount.toDP(2).toString(),
            remainingTokens: newTotalTokens.toDP(4).toString(),
            newBalance: newBalance.toNumber()
        });

    } catch (error: any) {
        logger.error(`Sell failed for ${userAddress}:`, error);
        const status = error.status || 500;
        const message = error.message || 'Failed to sell position.';
        res.status(status).json({ error: message, details: error.details });
    } finally {
        sellingPlayers.delete(userAddress); // Release the lock
    }
});

app.post('/api/nonce', nonceLimiter, async (req, res) => {
  const validation = NonceSchema.safeParse(req.body);
  if (!validation.success) {
    return res.status(400).json({ error: "Invalid input", details: validation.error.issues });
  }
  const { address } = validation.data;

  try {
    const lowercasedAddress = address.toLowerCase();
    
    // Find the user in the database
    const userResult = await pool.query('SELECT nonce FROM users WHERE address = $1', [lowercasedAddress]);

    let nonce: string;

    if (userResult && userResult.rowCount && userResult.rowCount > 0) {
      // --- EXISTING USER ---
      // Send them the nonce that is currently stored in the database.
      nonce = userResult.rows[0].nonce;
    } else {
      // --- NEW USER ---
      // Generate a new nonce, create the user, and send them the new nonce.
      nonce = generateNonce();
      await pool.query('INSERT INTO users (address, nonce) VALUES ($1, $2)', [lowercasedAddress, nonce]);
    }

    res.status(200).json({ nonce });

  } catch (error) {
    logger.error('Nonce retrieval failed:', { address, error });
    res.status(500).json({ error: 'Server error retrieving nonce.' });
  }
});

// --- 2. LOGIN (SIGNATURE VERIFICATION) ENDPOINT ---
app.post('/api/login', loginLimiter, async (req: AuthenticatedRequest, res) => {
  const validation = LoginSchema.safeParse(req.body);
  if (!validation.success) {
    return res.status(400).json({ error: "Invalid input", details: validation.error.issues });
  }
  const { message, signature } = validation.data;

  try {
    const siweMessage = new SiweMessage(message);
    const lowercasedAddress = siweMessage.address.toLowerCase();
    
    // 1. Get the user's current, authoritative nonce from the DB
    const userResult = await pool.query('SELECT nonce FROM users WHERE address = $1', [lowercasedAddress]);

    if (!userResult || userResult.rowCount === 0) {
      return res.status(422).json({ error: 'User not found. Please request a nonce first.' });
    }
    const dbNonce = userResult.rows[0].nonce;
    
    // 2. Verify the signature against the nonce from the database
    await siweMessage.verify({
      signature,
      nonce: dbNonce, // This is the critical check
    });
    
    // --- Verification Successful ---

    // 3. Invalidate the used nonce by generating a new one for the next login
    const newNonceForNextLogin = generateNonce();
    await pool.query('UPDATE users SET nonce = $1 WHERE address = $2', [newNonceForNextLogin, lowercasedAddress]);

    // Create and send the JWT
    const token = jwt.sign(
      { address: siweMessage.address },
      process.env.JWT_SECRET || 'default_secret',
      { expiresIn: '1d' }
    );
    res.status(200).json({ token });

  } catch (error) {
    logger.error('Login verification failed:', { error });
    res.status(401).json({ error: 'Verification failed' });
  }
});

// --- PROTECTED ROUTE EXAMPLE: GET USER BALANCE ---
app.get('/api/balance', authMiddleware, async (req: AuthenticatedRequest, res) => {
  const userAddress = req.user!.address;
  try {
    const result = await pool.query('SELECT balance FROM users WHERE address = $1', [userAddress.toLowerCase()]);
    if (result.rowCount === 0) {
      return res.status(404).json({ error: 'User not found' });
    }
    // Convert the string from the DB to a number for the JSON response
    const balance = new Decimal(result.rows[0].balance).toNumber();
    res.status(200).json({ balance });
  } catch (error) {
    res.status(500).json({ error: 'Database error' });
  }
});


const runTradingCycle = async () => {
    // ---- PREPARING STATE ----
    logger.info(`--- New round preparing ---`);
    io.emit('game:preparing', { countdown: GAME_PREPARING_TIME_MS / 1000 });

    const currentMode = 'RANDOM_WALK'; // 'MEAN_REVERSION'; or 'RANDOM_WALK'
    await redis.hset('game:state', 'mode', currentMode);
    logger.info(`Game mode for this round: ${currentMode}`);

    // Clean up all positions from the previous round
    const oldPlayerKeys = await redis.keys('game:round:player:*');
    if (oldPlayerKeys.length > 0) {
        await redis.del(oldPlayerKeys);
    }
    
    await redis.hmset('game:state', {
        phase: 'preparing',
        current_price: GBM_INITIAL_PRICE.toString(),
    });

    setTimeout(async () => {
        // ---- RUNNING STATE ----
        logger.info(`--- Trading round started ---`);
        await redis.hset('game:state', 'phase', 'running');
        io.emit('game:start');
        let currentMean = OU_LONG_TERM_MEAN;

        const gameInterval = setInterval(async () => {
            try {
                const currentPriceStr = await redis.hget('game:state', 'current_price');
                const currentPrice = new Decimal(currentPriceStr || GBM_INITIAL_PRICE.toString());

                // 1. Calculate the House's current risk
                const liability = await calculateHouseLiability(currentPrice);

                // 2. Calculate the crash probability for THIS tick based on that risk
                const crashProbability = calculateCrashProbability(liability);

                // 3. Roll the dice: Does the game crash?
                if (Math.random() < crashProbability) {
                    // ---- CRASHED STATE ----
                    clearInterval(gameInterval);
                    logger.info(`💥 GAME CRASHED! Liability was: $${liability.toFixed(2)}, Crash Prob: ${(crashProbability * 100).toFixed(4)}%`);
                    
                    await redis.hset('game:state', 'phase', 'crashed');
                    io.emit('game:crash', { price: currentPrice.toFixed(4) });

                    // Archive data, etc.
                    await archiveGameData(currentPrice);
                    
                    // Restart the cycle
                    setTimeout(runTradingCycle, 5000); 
                    return;
                }

                // 4. If not crashed, calculate the next price
                const dt = GAME_TICK_MS / 1000; // time step in seconds
                let nextPriceNum: number;// = generateNextPrice(currentPrice.toNumber(), GBM_MU, GBM_SIGMA, dt);

                if (currentMode === 'RANDOM_WALK') { // Default to the original Random Walk
                    // Use the existing GBM function
                    // Use the new Ornstein-Uhlenbeck function
                    nextPriceNum = generateNextPrice(
                        currentPrice.toNumber(),
                        GBM_MU,
                        GBM_SIGMA,
                        dt
                    );
                } else {

                    // slightly reduce `currentMean` in random instances
                    if (Math.random() < MEAN_REDUCTION_PROBABILITY) {
                        currentMean = Math.max(currentMean - MEAN_REDUCTION_AMOUNT, MIN_PRICE);
                    }

                    // use our mean reverting price formula
                    nextPriceNum = generateNextMeanRevertingPrice(
                        currentPrice.toNumber(),
                        currentMean,
                        OU_REVERSION_SPEED,
                        GBM_SIGMA, // We can share the same volatility parameter
                        dt
                    );
                }
                
                const nextPrice = new Decimal(nextPriceNum);

                await redis.hset('game:state', 'current_price', nextPrice.toFixed(8));
                
                // 5. Emit the new price to all clients
                io.emit('price:update', { price: nextPrice.toFixed(8) });

            } catch (error) {
                logger.error("Error in game loop:", error);
                clearInterval(gameInterval);
                // Consider a safe restart procedure here
                setTimeout(runTradingCycle, 10000);
            }
        }, GAME_TICK_MS);

    }, GAME_PREPARING_TIME_MS);
};
// A new interface for players who lost in the round
interface LosingPlayer {
    user_address: string;
    tokens_lost: string;
    cost_basis_lost: string;
}

async function archiveGameData(finalPrice: DecimalInstance) {
    try {
        // --- CORRECTED: Use SMEMBERS instead of KEYS ---
        const losingPlayerAddresses = await redis.smembers('game:round:active_players');
        if (losingPlayerAddresses.length === 0) {
            logger.info("No players to archive for this round.");
            return;
        }

        const pipeline = redis.pipeline();
        // --- CORRECTED: Build keys from the address list ---
        losingPlayerAddresses.forEach(address => pipeline.hgetall(`game:round:player:${address}`));
        const playerStates = await pipeline.exec();

        const playersToArchive: LosingPlayer[] = [];
        playerStates.forEach(([, state], index) => {
            if (state && 'totalTokens' in state && 'totalCost' in state) {
                // --- CORRECTED: Get address directly from the list ---
                const address = losingPlayerAddresses[index];
                playersToArchive.push({
                    user_address: address,
                    tokens_lost: state.totalTokens,
                    cost_basis_lost: state.totalCost,
                });
            }
        });

        // The rest of your function is perfect...
        const { data: roundData, error: roundError } = await supabase
            .from('trading_game_rounds')
            .insert({ crash_price: finalPrice.toFixed() })
            .select('id')
            .single();

        if (roundError) throw roundError;
        const roundId = roundData.id;

        if (playersToArchive.length > 0) {
            const betsToInsert = playersToArchive.map(player => ({
                round_id: roundId,
                ...player
            }));
            const { error: betsError } = await supabase.from('trading_game_losses').insert(betsToInsert);
            if (betsError) throw betsError;
        }

        logger.info(`Successfully archived trading game round ${roundId}.`);

    } catch (error) {
        logger.error("Failed to archive trading game data:", error);
    }
}

server.listen(PORT, () => {
  logger.info(`🚀 Server running on port ${PORT}`);
  // Start the trading loop once the server is running
  runTradingCycle();
});
